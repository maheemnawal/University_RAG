"""Tiny persistent vector store: numpy + JSON (no native DB library).

Chroma-compatible methods used by this project:
    add_documents(docs, ids=...)            upsert + save
    get(ids=None, where=None, include=...)  -> {"ids", "documents", "metadatas"}
    delete(ids=None, where=None)
    similarity_search_with_score(query, k, filter)  -> [(Document, distance)]
        distance = 1 - cosine similarity (lower is better, same as Chroma cosine space)

Files written to <path>/ :
    chunks.json   ids, texts, metadata
    vectors.npy   L2-normalised float32 embeddings
"""
import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

_OPS = {
    "$eq": lambda m, v: m == v,
    "$ne": lambda m, v: m != v,
    "$in": lambda m, v: m in v,
    "$nin": lambda m, v: m not in v,
    "$gt": lambda m, v: m is not None and m > v,
    "$gte": lambda m, v: m is not None and m >= v,
    "$lt": lambda m, v: m is not None and m < v,
    "$lte": lambda m, v: m is not None and m <= v,
}


def _match(meta: dict, where) -> bool:
    """Chroma-style metadata filter: {"k": v}, {"k": {"$in": [...]}}, $and, $or."""
    if not where:
        return True
    for key, cond in where.items():
        if key == "$and":
            if not all(_match(meta, c) for c in cond):
                return False
        elif key == "$or":
            if not any(_match(meta, c) for c in cond):
                return False
        elif isinstance(cond, dict):
            m = meta.get(key)
            for op, val in cond.items():
                try:
                    if not _OPS[op](m, val):
                        return False
                except TypeError:
                    return False
        elif meta.get(key) != cond:
            return False
    return True


class NPStore:
    def __init__(self, embedding, path):
        self.emb = embedding
        self.dir = Path(path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.metas: list[dict] = []
        self.vecs = np.zeros((0, 1), dtype="float32")
        chunks_f, vecs_f = self.dir / "chunks.json", self.dir / "vectors.npy"
        if chunks_f.exists() and vecs_f.exists():
            d = json.loads(chunks_f.read_text(encoding="utf-8"))
            self.ids, self.texts, self.metas = d["ids"], d["texts"], d["metas"]
            self.vecs = np.load(vecs_f)

    # ---- persistence -------------------------------------------------------
    def _save(self) -> None:
        (self.dir / "chunks.json").write_text(
            json.dumps({"ids": self.ids, "texts": self.texts, "metas": self.metas},
                       ensure_ascii=False),
            encoding="utf-8")
        np.save(self.dir / "vectors.npy", self.vecs)

    @staticmethod
    def _norm(a) -> np.ndarray:
        a = np.asarray(a, dtype="float32")
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

    # ---- write -------------------------------------------------------------
    def add_documents(self, docs, ids):
        ids = list(ids)
        self.delete(ids=ids, _save=False)
        if not docs:
            return
        v = self._norm(self.emb.embed_documents([d.page_content for d in docs]))
        self.vecs = v if len(self.ids) == 0 else np.vstack([self.vecs, v])
        self.ids += ids
        self.texts += [d.page_content for d in docs]
        self.metas += [dict(d.metadata) for d in docs]
        self._save()

    def delete(self, ids=None, where=None, _save=True):
        drop = set(ids or [])
        keep = [i for i, (x, m) in enumerate(zip(self.ids, self.metas))
                if x not in drop and not (where and _match(m, where))]
        if len(keep) == len(self.ids):
            return
        self.ids = [self.ids[i] for i in keep]
        self.texts = [self.texts[i] for i in keep]
        self.metas = [self.metas[i] for i in keep]
        self.vecs = self.vecs[keep] if keep else np.zeros((0, 1), dtype="float32")
        if _save:
            self._save()

    # ---- read --------------------------------------------------------------
    def get(self, ids=None, where=None, include=None, **_):
        want = set(ids) if ids is not None else None
        idx = [i for i, (x, m) in enumerate(zip(self.ids, self.metas))
               if (want is None or x in want) and _match(m, where)]
        return {"ids": [self.ids[i] for i in idx],
                "documents": [self.texts[i] for i in idx],
                "metadatas": [self.metas[i] for i in idx]}

    def similarity_search_with_score(self, query, k=4, filter=None):
        if not self.ids:
            return []
        q = self._norm([self.emb.embed_query(query)])[0]
        sims = self.vecs @ q
        order = [i for i in np.argsort(-sims) if _match(self.metas[i], filter)][:k]
        return [(Document(page_content=self.texts[i], metadata={**self.metas[i], "id": self.ids[i]}),
                 float(1.0 - sims[i])) for i in order]