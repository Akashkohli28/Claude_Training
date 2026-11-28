"""Orchestrates the 6 configurable RAG stages: build (ingest -> chunk -> tokenize -> embed ->
index -> persist) and retrieve (embed query -> filter -> search -> payload fetch -> abstain)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import chunk_documents
from .config import PipelineConfig
from .corpus import ingest
from .embedding import EmbeddingStage
from .indexing import SearchIndex
from .models import Document
from .tokenization import TokenizerStage, lexical_tokens
from .vectordb import make_store


class PipelineError(Exception):
    pass


@dataclass
class Hit:
    chunk_id: str
    score: float                 # dense cosine similarity (vectors are L2-normalized)
    rank: int
    payload: dict
    fused_score: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None


@dataclass
class RetrievalResult:
    hits: list = field(default_factory=list)
    abstained: bool = True
    reason: str = ""
    top_score: float = 0.0
    threshold: float = 0.0
    filters: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    query_tokens: list = field(default_factory=list)


class RAGPipeline:
    def __init__(self, config: PipelineConfig | None = None, client=None, corpus_root=None,
                 store_root=None, cache_dir=None, embedder_factory=None):
        self.config = config or PipelineConfig()
        self.client = client
        self.embedder_factory = embedder_factory  # optional override (used by offline tests)
        self.corpus_root = corpus_root
        self.store_root = store_root
        self.cache_dir = cache_dir
        self.documents: list = []
        self.chunks: list = []
        self.vectors = np.zeros((0, 1), np.float32)
        self.pos: dict[str, int] = {}
        self.index: SearchIndex | None = None
        self.embedder: EmbeddingStage | None = None
        self.store = None
        self.trace: dict = {}

    # ------------------------------------------------------------------ helpers
    @property
    def built(self) -> bool:
        return self.index is not None and len(self.chunks) > 0

    def _make_embedder(self) -> EmbeddingStage:
        if self.embedder_factory is not None:
            return self.embedder_factory(self.config.embedding, self.client, self.cache_dir)
        return EmbeddingStage(self.config.embedding, self.client, self.cache_dir)

    def _new_index(self) -> SearchIndex:
        c = self.config
        return SearchIndex(c.index, c.ef_search, use_bm25=(c.embedding == "hybrid"))

    # ------------------------------------------------------------------ build
    def build(self, documents: list[Document] | None = None) -> dict:
        """Run all 6 stages. State is replaced only if every stage succeeds."""
        c = self.config
        trace: dict = {"config": c.model_dump()}
        timings: dict = {}

        t = time.perf_counter()
        if documents is None:
            documents, trace["stage1"] = ingest(c.corpora, self.corpus_root)
        else:
            trace["stage1"] = {"documents": len(documents)}
        timings["stage1_ms"] = (time.perf_counter() - t) * 1000
        if not documents:
            raise PipelineError("No documents found. Load the synthetic corpus first.")

        t = time.perf_counter()
        chunks, trace["stage2"] = chunk_documents(documents, c.chunking, c.chunk_tokens, c.chunk_overlap)
        timings["stage2_ms"] = (time.perf_counter() - t) * 1000
        if not chunks:
            raise PipelineError("Chunking produced no chunks.")

        t = time.perf_counter()
        tok = TokenizerStage(c.tokenizer)
        trace["stage3"] = tok.process(chunks, budget=c.chunk_tokens)
        timings["stage3_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        embedder = self._make_embedder()
        vectors, trace["stage4"] = embedder.embed_chunks(chunks)
        timings["stage4_ms"] = (time.perf_counter() - t) * 1000

        index = self._new_index()
        t = time.perf_counter()
        trace["stage5"] = index.build(vectors, [ch.lex_tokens for ch in chunks])
        timings["stage5_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        store = make_store(c.vectordb, self.store_root)
        trace["stage6"] = store.rebuild(chunks, vectors)
        timings["stage6_ms"] = (time.perf_counter() - t) * 1000

        # commit
        self.chunks, self.vectors, self.index, self.embedder, self.store = chunks, vectors, index, embedder, store
        self.documents = documents
        self.pos = {ch.chunk_id: i for i, ch in enumerate(chunks)}
        trace["timings_ms"] = {k: round(v, 1) for k, v in timings.items()}
        self.trace = trace
        return trace

    def load_persisted(self) -> dict:
        """Rebuild the in-memory index from the configured vector DB (persistence check)."""
        c = self.config
        store = make_store(c.vectordb, self.store_root)
        chunks, vectors = store.load_all()
        if not chunks:
            raise PipelineError(f"No persisted collection found in {c.vectordb}.")
        embedder = self._make_embedder()
        if embedder.embed_query("dimension probe").shape[0] != vectors.shape[1]:
            raise PipelineError("Persisted vectors were built with a different embedding model.")
        for ch in chunks:
            ch.lex_tokens = lexical_tokens(ch.text)
        index = self._new_index()
        stats = index.build(vectors, [ch.lex_tokens for ch in chunks])
        self.chunks, self.vectors, self.index, self.embedder, self.store = chunks, vectors, index, embedder, store
        self.pos = {ch.chunk_id: i for i, ch in enumerate(chunks)}
        self.trace = {"config": c.model_dump(), "stage5": stats, "loaded_from_store": len(chunks)}
        return self.trace

    def set_ef_search(self, ef: int) -> None:
        self.config.ef_search = int(ef)
        if self.index is not None:
            self.index.set_ef_search(ef)

    # ------------------------------------------------------------------ retrieve
    def retrieve(self, query: str, filters: dict | None = None, top_k: int | None = None) -> RetrievalResult:
        c = self.config
        k = top_k or c.top_k
        res = RetrievalResult(threshold=c.abstain_threshold, filters=dict(filters or {}))
        if not self.built:
            res.reason = "index_empty"
            return res

        t = time.perf_counter()
        if self.embedder.option == "openrouter":
            self.embedder.client = self.client  # always use the current (possibly key-less) client
        qvec = self.embedder.embed_query(query)
        q_tokens = lexical_tokens(query)
        res.query_tokens = q_tokens
        res.timings_ms["embed_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        allowed = None
        ids = self.store.filter_ids(filters)
        if ids is not None:
            allowed = {self.pos[i] for i in ids if i in self.pos}
            if not allowed:
                res.reason = "no_documents_match_filters"
                res.timings_ms["filter_ms"] = (time.perf_counter() - t) * 1000
                return res
        res.timings_ms["filter_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        cands = self.index.search(qvec, q_tokens, k, allowed)
        res.timings_ms["search_ms"] = (time.perf_counter() - t) * 1000

        t = time.perf_counter()
        payloads = self.store.get_payloads([self.chunks[x["idx"]].chunk_id for x in cands])
        res.timings_ms["db_fetch_ms"] = (time.perf_counter() - t) * 1000
        for r, cand in enumerate(cands):
            cid = self.chunks[cand["idx"]].chunk_id
            res.hits.append(Hit(
                chunk_id=cid,
                score=float(self.vectors[cand["idx"]] @ qvec),
                rank=r + 1,
                payload=payloads.get(cid) or self.chunks[cand["idx"]].payload(),
                fused_score=float(cand["score"]),
                dense_rank=cand["dense_rank"],
                bm25_rank=cand["bm25_rank"],
            ))
        if not res.hits:
            res.reason = "no_candidates"
            return res

        res.top_score = max(h.score for h in res.hits)
        if res.top_score < c.abstain_threshold:
            res.reason = f"below_threshold ({res.top_score:.2f} < {c.abstain_threshold:.2f})"
            return res
        if c.require_lexical_support:
            q_set = set(q_tokens)
            if not any(q_set & set(self.chunks[self.pos[h.chunk_id]].lex_tokens) for h in res.hits):
                res.reason = "no_lexical_support"
                return res
        res.abstained = False
        return res
