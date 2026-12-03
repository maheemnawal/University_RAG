"""Load -> clean -> chunk -> embed -> persist in Chroma.

Re-running only embeds new/changed files (sha256 of file bytes + metadata row, kept in a manifest).
Usage:  python -m app.ingest [--config B] [--all] [--force]
"""
import argparse
import hashlib
import json
import re
import threading
from datetime import date
from pathlib import Path

import pandas as pd
from langchain_community.document_loaders import CSVLoader, Docx2txtLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .providers import AppEmbeddings, embed_tag

META_COLUMNS = ["filename", "source_url", "category", "format", "version", "effective_date",
                "access_level", "synthetic", "scraped_on", "doc_family"]
_LOCK = threading.RLock()
_EMB = None


def _embeddings():
    global _EMB
    if _EMB is None:
        _EMB = AppEmbeddings()
    return _EMB


def collection_name(cfg: str) -> str:
    return f"ntu_{cfg.lower()}_{embed_tag()}"


def get_vectorstore(collection: str):
    from .npstore import NPStore

    return NPStore(_embeddings(), config.STORAGE_DIR / "np_store" / collection)


# ---- metadata ------------------------------------------------------------
def read_metadata() -> pd.DataFrame:
    """metadata.csv + computed `status`: older versions of the same doc_family are 'superseded'."""
    if config.META_PATH.exists():
        df = pd.read_csv(config.META_PATH, dtype=str).fillna("")
    else:
        df = pd.DataFrame(columns=META_COLUMNS)
    for col in META_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df.drop_duplicates("filename", keep="last").reset_index(drop=True)
    df["access_level"] = df["access_level"].replace("", "public")
    df["doc_family"] = [f or Path(n).stem for f, n in zip(df["doc_family"], df["filename"])]
    df["status"] = "current"
    for _, grp in df.groupby("doc_family"):
        if len(grp) > 1:
            newest = grp["effective_date"].max()
            df.loc[grp.index[grp["effective_date"] != newest], "status"] = "superseded"
    return df


def upsert_metadata(rows: list[dict]) -> None:
    with _LOCK:
        df = read_metadata().drop(columns=["status"])
        names = {r["filename"] for r in rows}
        df = df[~df["filename"].isin(names)]
        new = pd.DataFrame(rows).reindex(columns=META_COLUMNS).fillna("")
        pd.concat([df, new], ignore_index=True).to_csv(config.META_PATH, index=False)


def _drop_metadata(filename: str) -> None:
    df = read_metadata().drop(columns=["status"])
    df[df["filename"] != filename].to_csv(config.META_PATH, index=False)


# ---- loading / cleaning / chunking ---------------------------------------
def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(\w)", r"\1", text)     
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_file(path: Path) -> list[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return PyPDFLoader(str(path)).load()
    if ext == ".docx":
        return Docx2txtLoader(str(path)).load()
    if ext in (".md", ".txt"):
        return TextLoader(str(path), encoding="utf-8", autodetect_encoding=True).load()
    if ext == ".csv":
        rows = CSVLoader(str(path), encoding="utf-8").load()
        text = "\n".join(r.page_content.replace("\n", " | ") for r in rows)
        return [Document(page_content=text, metadata={})]
    raise ValueError(f"Unsupported file type: {ext}")


def file_to_chunks(path: Path, row: dict, size: int, overlap: int) -> list[Document]:
    pages = []
    for d in load_file(path):
        text = clean_text(d.page_content)
        if len(text) >= 50: 
            page = int(d.metadata["page"]) + 1 if path.suffix.lower() == ".pdf" else 0
            pages.append(Document(page_content=text, metadata={"page": page}))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""])
    chunks = splitter.split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata = { 
            "source": row["filename"], "chunk_id": f"{row['filename']}::c{i}", "page": c.metadata["page"],
            "category": row["category"], "version": row["version"],
            "effective_date": row["effective_date"], "access_level": row["access_level"],
            "source_url": row["source_url"], "status": row["status"],
            "doc_family": row["doc_family"], "synthetic": str(row["synthetic"]),
        }
    return chunks


# ---- incremental indexing ------------------------------------------------
def _signature(path: Path, row: dict) -> str:
    h = hashlib.sha256(path.read_bytes())
    h.update(json.dumps(row, sort_keys=True).encode())
    return h.hexdigest()


def _load_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
    return {}


def index_all(cfg: str | None = None, force: bool = False) -> dict:
    """Index data/raw according to metadata.csv. Unchanged files are skipped (no re-embedding)."""
    cfg = (cfg or config.DEFAULT_CONFIG).upper()
    size, overlap = config.CHUNK_CONFIGS[cfg]
    coll = collection_name(cfg)
    stats = {"config": cfg, "collection": coll, "added": 0, "skipped": 0,
             "removed": 0, "chunks_added": 0, "failed": []}
    with _LOCK:
        vs = get_vectorstore(coll)
        manifest = _load_manifest()
        entry = manifest.setdefault(coll, {})
        df = read_metadata()
        present = set(df["filename"])

        for fn in [f for f in entry if f not in present]:
            vs.delete(ids=entry.pop(fn)["ids"])
            stats["removed"] += 1

        for _, r in df.iterrows():
            row, fn = r.to_dict(), r["filename"]
            path = config.RAW_DIR / fn
            if not path.exists():
                stats["failed"].append({"filename": fn, "reason": "file missing in data/raw"})
                continue
            sig = _signature(path, row)
            if not force and fn in entry and entry[fn]["sig"] == sig:
                stats["skipped"] += 1
                continue
            try:
                chunks = file_to_chunks(path, row, size, overlap)
            except Exception as e:  
                stats["failed"].append({"filename": fn, "reason": f"{type(e).__name__}: {e}"})
                continue
            if not chunks:
                stats["failed"].append({"filename": fn, "reason": "no extractable text (scanned?)"})
                continue
            if fn in entry:
                vs.delete(ids=entry[fn]["ids"])
            ids = [c.metadata["chunk_id"] for c in chunks]
            vs.add_documents(chunks, ids=ids)
            entry[fn] = {"sig": sig, "ids": ids}
            stats["added"] += 1
            stats["chunks_added"] += len(ids)

        config.MANIFEST_PATH.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return stats


# ---- authorized upload ---------------------------------------------------
def save_upload(content: bytes, filename: str, category: str, version: str,
                effective_date: str, access_level: str, source_url: str = "") -> dict:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    ext = Path(name).suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise ValueError(f"Unsupported file type {ext!r}. Allowed: {sorted(config.ALLOWED_EXT)}")
    if not content:
        raise ValueError("Uploaded file is empty.")
    if len(content) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds {config.MAX_UPLOAD_MB} MB.")
    if ext == ".pdf" and not content.startswith(b"%PDF"):
        raise ValueError("File content is not a valid PDF.")
    if ext == ".docx" and not content.startswith(b"PK"):
        raise ValueError("File content is not a valid DOCX.")
    if ext in (".txt", ".md", ".csv"):
        try:
            content.decode("utf-8")
        except UnicodeDecodeError as e:
            raise ValueError("Text files must be UTF-8 encoded.") from e
    if access_level not in config.ROLE_ACCESS["admin"]:
        raise ValueError("access_level must be public, faculty or admin.")
    try:
        date.fromisoformat(effective_date)
    except ValueError as e:
        raise ValueError("effective_date must be YYYY-MM-DD.") from e
    if not category.strip() or not version.strip():
        raise ValueError("category and version are required.")

    with _LOCK:
        (config.RAW_DIR / name).write_bytes(content)
        upsert_metadata([{
            "filename": name, "source_url": source_url, "category": category.strip(),
            "format": ext.lstrip("."), "version": version.strip(), "effective_date": effective_date,
            "access_level": access_level, "synthetic": "True", "scraped_on": str(date.today()),
            "doc_family": "",
        }])
        stats = index_all()
        bad = [f for f in stats["failed"] if f["filename"] == name]
        if bad:  
            (config.RAW_DIR / name).unlink(missing_ok=True)
            _drop_metadata(name)
            raise ValueError(f"Could not index {name}: {bad[0]['reason']}")
    return {"filename": name, **stats}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Index documents into Chroma")
    ap.add_argument("--config", default=config.DEFAULT_CONFIG, choices=list(config.CHUNK_CONFIGS))
    ap.add_argument("--all", action="store_true", help="index configs A, B and C")
    ap.add_argument("--force", action="store_true", help="re-embed everything")
    args = ap.parse_args()
    for c in (config.CHUNK_CONFIGS if args.all else [args.config]):
        print(json.dumps(index_all(c, args.force), indent=2))
