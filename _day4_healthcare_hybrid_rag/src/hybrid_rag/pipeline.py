"""End-to-end hybrid RAG pipeline: dense + BM25 -> RRF -> cross-encoder rerank -> LLM."""
from __future__ import annotations
import time
from . import guardrails as G
from . import llm, store
from .bm25 import BM25Index
from .config import load_config, merge
from .embed import Embedder
from .fusion import rrf
from .metrics import LiveStats
from .rerank import Reranker

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


class RagPipeline:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.stats = LiveStats()
        self._col = self._bm25 = None
        self._meta: dict[str, dict] = {}
        self.reload()

    # ---- index handles ----
    def reload(self):
        self._col = self._bm25 = None
        self._meta = {}

    def _ensure(self, cfg):
        if self._col is None:
            self._col = store.get_collection()
            self._bm25 = BM25Index.load()
            got = self._col.get(include=["documents", "metadatas"])
            self._meta = {i: {"text": d, "meta": m} for i, d, m in
                          zip(got["ids"], got["documents"], got["metadatas"])}
        return self._col, self._bm25

    # ---- retrieval ----
    def retrieve(self, query: str, mode: str = "hybrid_rerank", overrides: dict | None = None,
                 where: dict | None = None, pool: int | None = None) -> dict:
        cfg = merge(self.cfg, overrides)
        col, bm = self._ensure(cfg)
        r, rr = cfg["retrieval"], cfg["rerank"]
        t = {}
        dense, sparse = [], []
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            qv = Embedder(cfg).encode_query(query)
            dense = store.dense_search(col, qv, r["top_k_dense"], where)
            t["dense_ms"] = (time.perf_counter() - t0) * 1000
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            t0 = time.perf_counter()
            sparse = bm.search(query, cfg, r["top_k_bm25"], where)
            t["bm25_ms"] = (time.perf_counter() - t0) * 1000
        drank = {i: n for n, (i, _) in enumerate(dense, 1)}
        brank = {i: n for n, (i, _) in enumerate(sparse, 1)}
        t0 = time.perf_counter()
        if mode == "dense":
            fused = [{"id": i, "score": s} for i, s in dense]
        elif mode == "bm25":
            fused = [{"id": i, "score": s} for i, s in sparse]
        else:
            fused = rrf({"dense": [i for i, _ in dense], "bm25": [i for i, _ in sparse]},
                        {"dense": r["weight_dense"], "bm25": r["weight_bm25"]}, r["rrf_k"])
        t["fusion_ms"] = (time.perf_counter() - t0) * 1000
        candidates = [d["id"] for d in fused]
        rerank_scores: dict[str, float] = {}
        order = fused
        if mode == "hybrid_rerank" and fused:
            t0 = time.perf_counter()
            top = fused[: pool or rr.get("rerank_pool", 10)]
            scores = Reranker(cfg).score(query, [self._meta[d["id"]]["text"] for d in top])
            rerank_scores = {d["id"]: s for d, s in zip(top, scores)}
            order = sorted(top, key=lambda d: -rerank_scores[d["id"]])
            candidates = [d["id"] for d in order] + [d["id"] for d in fused[len(top):]]
            t["rerank_ms"] = (time.perf_counter() - t0) * 1000
        n = rr["rerank_top_n"]
        ev = []
        for d in order[:n]:
            m = self._meta[d["id"]]
            ev.append({"id": d["id"], "doc_id": m["meta"]["doc_id"], "section": m["meta"]["section"],
                       "source": m["meta"].get("source", ""), "text": m["text"],
                       "dense_rank": drank.get(d["id"]), "bm25_rank": brank.get(d["id"]),
                       "rrf_score": d["score"] if mode in ("hybrid", "hybrid_rerank") else None,
                       "rerank_score": rerank_scores.get(d["id"])})
        top_score = ev[0]["rerank_score"] if ev and mode == "hybrid_rerank" else None
        top_dense = dense[0][1] if dense else 0.0
        # Abstain only when BOTH signals are weak: the cross-encoder is harsh on paraphrases,
        # so a strong dense match alone keeps an in-scope question answerable.
        abstain = mode == "hybrid_rerank" and (not ev or (
            top_score < rr["min_rerank_score"] and top_dense < rr.get("min_dense_similarity", 0.45)))
        return {"evidence": ev, "candidates": candidates, "timings": t,
                "top_score": top_score, "top_dense_sim": top_dense, "abstain": abstain}

    # ---- full request, streaming events ----
    def ask_stream(self, question: str, overrides: dict | None = None, where: dict | None = None):
        cfg = merge(self.cfg, overrides)
        t_start = time.perf_counter()
        rec: dict = {}
        if G.is_emergency(question):
            rec.update(emergency=True, escalated=True, total_ms=(time.perf_counter() - t_start) * 1000)
            self.stats.record(**rec)
            yield {"type": "emergency", "message": G.EMERGENCY_MESSAGE}
            yield {"type": "done", "timings": rec}
            return
        if G.is_unsafe_advice(question):
            rec.update(refused=True, escalated=True, total_ms=(time.perf_counter() - t_start) * 1000)
            self.stats.record(**rec)
            yield {"type": "refusal", "message": G.UNSAFE_MESSAGE}
            yield {"type": "done", "timings": rec}
            return
        safe_q = G.scrub_pii(question)  # all downstream use sees only the scrubbed text
        res = self.retrieve(safe_q, "hybrid_rerank", overrides, where)
        rec["evidence_ms"] = (time.perf_counter() - t_start) * 1000
        rec.update(res["timings"])
        yield {"type": "evidence", "evidence": [{k: v for k, v in e.items()} for e in res["evidence"]],
               "top_score": res["top_score"], "timings": res["timings"]}
        if res["abstain"]:
            rec.update(abstained=True, escalated=True, total_ms=(time.perf_counter() - t_start) * 1000)
            self.stats.record(**rec)
            yield {"type": "abstain", "message": G.ABSTAIN_MESSAGE}
            yield {"type": "done", "timings": rec}
            return
        msgs = llm.build_messages(safe_q, res["evidence"])
        text, usage, first = "", {}, None
        t_llm = time.perf_counter()
        try:
            for kind, val in llm.stream_answer(cfg, msgs):
                if kind == "token":
                    if first is None:
                        first = time.perf_counter()
                        rec["ttft_ms"] = (first - t_start) * 1000
                    text += val
                    yield {"type": "token", "text": val}
                else:
                    usage = val
        except llm.LLMUnavailable as e:
            yield {"type": "error", "message": str(e)}
        except Exception as e:  # network / API errors
            yield {"type": "error", "message": f"Generation failed: {type(e).__name__}"}
        rec["llm_ms"] = (time.perf_counter() - t_llm) * 1000
        rec["total_ms"] = (time.perf_counter() - t_start) * 1000
        rec.update(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   cost=usage.get("cost"))
        if usage.get("completion_tokens") and rec["llm_ms"]:
            rec["tokens_per_sec"] = usage["completion_tokens"] / (rec["llm_ms"] / 1000)
        valid = {(e["doc_id"], e["section"]) for e in res["evidence"]}
        cites = [{"doc_id": d, "section": s, "valid": (d, s) in valid} for d, s in llm.extract_citations(text)]
        self.stats.record(**rec)
        yield {"type": "done", "disclaimer": G.DISCLAIMER, "citations": cites, "usage": usage, "timings": rec}
