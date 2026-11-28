"""STEP 5/6 - Dual index: (a) HNSW vector index (Chroma) + BM25, (b) entity-relation graph (NetworkX)."""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk, chunk_docs
from .config import HyperParams
from .embeddings import embed_texts, node2vec_embeddings, embedder_name
from .entities import extract_entities, extract_triples
from .ingest import Doc

_w = re.compile(r"[a-z0-9]+")


def tokenize(t: str) -> list[str]:
    return _w.findall(t.lower())


@dataclass
class KnowledgeIndex:
    params: HyperParams
    chunks: list[Chunk] = field(default_factory=list)
    by_id: dict[str, Chunk] = field(default_factory=dict)
    graph: nx.MultiDiGraph = field(default_factory=nx.MultiDiGraph)
    chunk_entities: dict[str, list[str]] = field(default_factory=dict)
    entity_chunks: dict[str, set[str]] = field(default_factory=dict)
    node_vecs: dict = field(default_factory=dict)
    build_stats: dict = field(default_factory=dict)
    _coll: object = None
    _bm25: BM25Okapi | None = None

    # ---- build -------------------------------------------------------------------------------
    @classmethod
    def build(cls, docs: list[Doc], params: HyperParams | None = None, use_llm_extraction: bool = False) -> "KnowledgeIndex":
        import chromadb
        p = params or HyperParams()
        ix = cls(params=p)
        t0 = time.perf_counter()
        ix.chunks = chunk_docs(docs, p.chunk_size, p.chunk_overlap)
        ix.by_id = {c.id: c for c in ix.chunks}

        # entity-relation graph
        for c in ix.chunks:
            ents = extract_entities(c.text)
            ix.chunk_entities[c.id] = ents
            for e in ents:
                ix.entity_chunks.setdefault(e, set()).add(c.id)
                if e not in ix.graph:
                    ix.graph.add_node(e)
            for t in extract_triples(c.text, c.id, use_llm=use_llm_extraction):
                ix.graph.add_edge(t.head, t.tail, rel=t.rel, chunk=t.chunk_id)
        ix.node_vecs = node2vec_embeddings(ix.graph)

        # dense HNSW index
        vecs = embed_texts([c.text for c in ix.chunks]) if ix.chunks else np.zeros((0, 1024), np.float32)
        client = chromadb.EphemeralClient()
        ix._coll = client.create_collection(f"kb_{uuid.uuid4().hex[:10]}", metadata={"hnsw:space": "cosine"})
        if ix.chunks:
            ix._coll.add(ids=[c.id for c in ix.chunks], embeddings=vecs.tolist(),
                         documents=[c.text for c in ix.chunks],
                         metadatas=[{"source": c.source, "area": c.practice_area} for c in ix.chunks])
        ix._bm25 = BM25Okapi([tokenize(c.text) for c in ix.chunks]) if ix.chunks else None
        ix.build_stats = {
            "chunks": len(ix.chunks), "entities": ix.graph.number_of_nodes(),
            "relations": ix.graph.number_of_edges(), "embedder": embedder_name(),
            "build_ms": round((time.perf_counter() - t0) * 1000),
        }
        return ix

    # ---- retrieval primitives ------------------------------------------------------------------
    def vector_search(self, query: str, n: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self.chunks:
            return []
        q = embed_texts([query], is_query=True)[0]
        res = self._coll.query(query_embeddings=[q.tolist()], n_results=min(len(self.chunks), n * 3 if allowed else n))
        out = [(i, 1 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
        if allowed is not None:
            out = [o for o in out if o[0] in allowed]
        return out[:n]

    def bm25_search(self, query: str, n: int = 10, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if not self._bm25:
            return []
        sc = self._bm25.get_scores(tokenize(query))
        order = np.argsort(-sc)
        out = [(self.chunks[i].id, float(sc[i])) for i in order if sc[i] > 0]
        if allowed is not None:
            out = [o for o in out if o[0] in allowed]
        return out[:n]

    def link_entities(self, query: str) -> list[str]:
        """Entity resolution for the query: alias map + provision regex + token match to node names."""
        found = [e for e in extract_entities(query) if e in self.graph]
        ql = query.lower()
        for n in self.graph.nodes:
            if n not in found and len(n) > 3 and n.lower() in ql:
                found.append(n)
        return found

    def expand(self, seeds: list[str], k: int | None = None, allowed_nodes: set[str] | None = None,
               allowed_edges: set[tuple] | None = None) -> tuple[dict[str, int], list[tuple[str, str, str]]]:
        """BFS k-hop expansion over the undirected view. Returns node->hop and traversed (h, rel, t) edges."""
        k = self.params.hop_radius if k is None else k
        dist = {s: 0 for s in seeds if s in self.graph and (allowed_nodes is None or s in allowed_nodes)}
        frontier = list(dist)
        edges: list[tuple[str, str, str]] = []
        for hop in range(1, k + 1):
            nxt = []
            for u in frontier:
                for _, v, d in list(self.graph.out_edges(u, data=True)) + [(a, b, dd) for b, a, dd in self.graph.in_edges(u, data=True)]:
                    if allowed_nodes is not None and v not in allowed_nodes:
                        continue
                    e = (u, d["rel"], v) if self.graph.has_edge(u, v) else (v, d["rel"], u)
                    if allowed_edges is not None and e not in allowed_edges:
                        continue
                    edges.append(e)
                    if v not in dist:
                        dist[v] = hop
                        nxt.append(v)
            frontier = nxt
        return dist, list(dict.fromkeys(edges))

    def edge_chunks(self, h: str, t: str) -> set[str]:
        return {d["chunk"] for d in (self.graph.get_edge_data(h, t) or {}).values()}
