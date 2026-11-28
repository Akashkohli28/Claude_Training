"""Stage 5 - Index & fusion structures: FAISS flat exact, FAISS HNSW, and Hybrid RRF (BM25 + dense)."""
from __future__ import annotations

import time

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import HNSW_EF_CONSTRUCTION, HNSW_EF_SEARCH_DEFAULT, HNSW_M, RRF_K


class SearchIndex:
    def __init__(self, kind: str = "hnsw", ef_search: int = HNSW_EF_SEARCH_DEFAULT, use_bm25: bool = False):
        """kind: 'flat' (IndexFlatIP) or 'hnsw' (IndexHNSWFlat). use_bm25 fuses BM25 via RRF."""
        if kind == "hybrid_rrf":
            kind, use_bm25 = "hnsw", True
        self.kind = kind
        self.ef_search = ef_search
        self.use_bm25 = use_bm25
        self.index = None
        self.bm25: BM25Okapi | None = None
        self.ntotal = 0
        self.stats: dict = {}

    def build(self, vectors: np.ndarray, lex_tokens: list[list[str]]) -> dict:
        t0 = time.perf_counter()
        n, d = vectors.shape if vectors.ndim == 2 and len(vectors) else (0, 0)
        self.ntotal = n
        self.index = None
        self.bm25 = None
        if n:
            v = np.ascontiguousarray(vectors, dtype=np.float32)
            if self.kind == "flat":
                self.index = faiss.IndexFlatIP(d)
            else:
                self.index = faiss.IndexHNSWFlat(d, HNSW_M, faiss.METRIC_INNER_PRODUCT)
                self.index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
                self.index.hnsw.efSearch = self.ef_search
            self.index.add(v)
            if self.use_bm25:
                self.bm25 = BM25Okapi([t or ["_empty_"] for t in lex_tokens])
        build_ms = (time.perf_counter() - t0) * 1000
        mem = int(faiss.serialize_index(self.index).nbytes) if self.index is not None else 0
        if lex_tokens and self.use_bm25:
            mem += sum(len(t) for toks in lex_tokens for t in toks) + 8 * sum(len(toks) for toks in lex_tokens)
        self.stats = {
            "type": {"flat": "IndexFlatIP", "hnsw": "IndexHNSWFlat"}[self.kind] + (" + BM25 (RRF)" if self.use_bm25 else ""),
            "vectors": n,
            "dim": d,
            "build_ms": round(build_ms, 2),
            "memory_bytes": mem,
            "memory_kb": round(mem / 1024, 1),
            "params": (
                {"M": HNSW_M, "efConstruction": HNSW_EF_CONSTRUCTION, "efSearch": self.ef_search}
                if self.kind == "hnsw" else {"exact": True}
            ) | ({"rrf_k": RRF_K} if self.use_bm25 else {}),
        }
        return self.stats

    def set_ef_search(self, ef: int) -> None:
        self.ef_search = int(ef)
        if self.index is not None and self.kind == "hnsw":
            self.index.hnsw.efSearch = self.ef_search
            self.stats.setdefault("params", {})["efSearch"] = self.ef_search

    def search(self, qvec: np.ndarray, q_tokens: list[str], k: int, allowed: set[int] | None = None) -> list[dict]:
        """Return up to k candidates: {idx, score, dense_rank, bm25_rank}. Higher score = better."""
        if self.index is None or self.ntotal == 0:
            return []
        fetch = self.ntotal if allowed is not None else min(self.ntotal, max(k * 4, 20))
        scores, ids = self.index.search(np.ascontiguousarray(qvec[None, :], dtype=np.float32), fetch)
        dense = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0 and (allowed is None or int(i) in allowed)]
        if not self.use_bm25 or self.bm25 is None:
            return [{"idx": i, "score": s, "dense_rank": r + 1, "bm25_rank": None} for r, (i, s) in enumerate(dense[:k])]

        bm = self.bm25.get_scores(q_tokens or ["_empty_"])
        order = [int(i) for i in np.argsort(-bm) if bm[i] > 0 and (allowed is None or int(i) in allowed)][: max(k * 4, 20)]
        fused: dict[int, dict] = {}
        for r, (i, _) in enumerate(dense[: max(k * 4, 20)]):
            e = fused.setdefault(i, {"idx": i, "score": 0.0, "dense_rank": None, "bm25_rank": None})
            e["score"] += 1.0 / (RRF_K + r + 1)
            e["dense_rank"] = r + 1
        for r, i in enumerate(order):
            e = fused.setdefault(i, {"idx": i, "score": 0.0, "dense_rank": None, "bm25_rank": None})
            e["score"] += 1.0 / (RRF_K + r + 1)
            e["bm25_rank"] = r + 1
        return sorted(fused.values(), key=lambda e: -e["score"])[:k]
