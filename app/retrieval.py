"""Dense / BM25 / hybrid (RRF) retrieval. RBAC + metadata filters are applied BEFORE ranking."""
import re
import threading
from dataclasses import dataclass

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from . import config

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def allowed_levels(role: str) -> set[str]:
    return config.ROLE_ACCESS.get(role, {"public"})


@dataclass(frozen=True)
class Filters:
    role: str = "student"
    category: str | None = None
    source: str | None = None
    include_outdated: bool = False

    def chroma(self) -> dict:
        """Filter pushed into the vector DB, so forbidden chunks are never even scored."""
        conds = [{"access_level": {"$in": sorted(allowed_levels(self.role))}}]
        if self.category:
            conds.append({"category": {"$eq": self.category}})
        if self.source:
            conds.append({"source": {"$eq": self.source}})
        if not self.include_outdated:
            conds.append({"status": {"$eq": "current"}})
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def match(self, meta: dict) -> bool:
        """Same rules in Python, used to build the BM25 pool."""
        return (meta.get("access_level") in allowed_levels(self.role)
                and (not self.category or meta.get("category") == self.category)
                and (not self.source or meta.get("source") == self.source)
                and (self.include_outdated or meta.get("status", "current") == "current"))


@dataclass
class Hit:
    doc: Document
    score: float  


class Retriever:
    def __init__(self, vectorstore):
        self.vs = vectorstore
        self._lock = threading.RLock()
        self.refresh()

    def refresh(self) -> None:
        """Reload chunks from Chroma (after upload) and drop cached BM25 indexes."""
        with self._lock:
            data = self.vs.get(include=["documents", "metadatas"])
            self.chunks = [Document(page_content=t, metadata=m)
                           for t, m in zip(data["documents"], data["metadatas"])]
            self._bm25 = {}

    # -- individual methods --------------------------------------------------
    def dense(self, q: str, k: int, f: Filters) -> list[Hit]:
        try:
            res = self.vs.similarity_search_with_score(q, k=k, filter=f.chroma())
        except ValueError: 
            return []
        return [Hit(d, 1.0 - dist) for d, dist in res] 

    def keyword(self, q: str, k: int, f: Filters) -> list[Hit]:
        with self._lock:
            if f not in self._bm25:
                pool = [c for c in self.chunks if f.match(c.metadata)]
                index = BM25Okapi([tokenize(c.page_content) for c in pool]) if pool else None
                self._bm25[f] = (pool, index)
            pool, index = self._bm25[f]
        tokens = tokenize(q)
        if index is None or not tokens:
            return []
        scores = index.get_scores(tokens)
        qset = set(tokens)
        cand = [i for i in range(len(pool)) if qset & set(tokenize(pool[i].page_content))]
        order = sorted(cand, key=lambda i: scores[i], reverse=True)[:k]
        return [Hit(pool[i], float(scores[i])) for i in order]

    @staticmethod
    def rrf(rankings: list[list[Hit]], k: int) -> list[Hit]:
        scores, docs = {}, {}
        for ranking in rankings:
            for rank, h in enumerate(ranking, 1):
                cid = h.doc.metadata["chunk_id"]
                docs[cid] = h.doc
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (config.RRF_K + rank)
        top = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(docs[c], scores[c]) for c in top]

    # -- public entry point ----------------------------------------------------
    def retrieve(self, q: str, mode: str, k: int, f: Filters,
                 min_score: float | None = None, apply_threshold: bool = True):
        """Return (hits, best_dense_cosine).

        Relevance gate: if the best DENSE cosine under the same filters is below `min_score`,
        nothing is returned (abstain). One gate for all modes keeps modes comparable, because
        BM25 and RRF scores have different scales and cannot share a threshold.
        """
        if mode not in ("dense", "keyword", "hybrid"):
            raise ValueError(f"Unknown mode: {mode}")
        min_score = config.MIN_DENSE_SCORE if min_score is None else min_score
        pool = max(k * 3, 10)
        dense_hits = self.dense(q, pool, f) if (mode != "keyword" or apply_threshold) else []
        best = dense_hits[0].score if dense_hits else 0.0
        if apply_threshold and best < min_score:
            return [], best
        if mode == "dense":
            hits = [h for h in dense_hits if h.score >= min_score] if apply_threshold else dense_hits
        elif mode == "keyword":
            hits = self.keyword(q, k, f)
        else:
            hits = self.rrf([dense_hits, self.keyword(q, pool, f)], k)
        return hits[:k], best
