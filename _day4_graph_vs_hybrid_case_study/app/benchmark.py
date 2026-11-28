"""Offline benchmark: single-hop lookups vs multi-hop dependency queries, both pipelines."""
from __future__ import annotations
import json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import llm as L
from .config import ROOT, RESULTS_DIR

QA = ROOT / "benchmark" / "qa.jsonl"


def load_qa() -> list[dict]:
    return [json.loads(l) for l in open(QA)]


def judge_faithful(question: str, context: str, answer: str) -> float | None:
    try:
        raw, _ = L.chat("You are a strict grader.", (
            'Using ONLY the CONTEXT, is every factual claim in the ANSWER supported? Reply JSON only: {"faithful": 0 or 1}\n\n'
            f"CONTEXT:\n{context[:6000]}\n\nQUESTION: {question}\n\nANSWER:\n{answer}"), 40, 0.0)
        return float(json.loads(raw[raw.index("{"):raw.rindex("}") + 1])["faithful"])
    except Exception:
        return None


def pct(v, p):
    return float(np.percentile(v, p)) if v else None


def label(x: float | None, kind: str) -> str:
    if x is None: return "n/a"
    if kind == "acc":
        return "High" if x >= 0.85 else "Moderate–High" if x >= 0.7 else "Low–Moderate" if x >= 0.45 else "Low"
    return "Low" if x < 4000 else "Moderate" if x < 7000 else "Moderate–High" if x < 12000 else "High"   # latency ms


def run(pipes, hp: dict, area_override: str | None = None, progress=None, workers: int = 1) -> dict:
    qa = load_qa()
    out = {"per_question": [], "modes": {}}
    jobs = [(m, it) for it in qa for m in ("hybrid", "graph")]

    def one(job):
        m, it = job
        r = pipes.run(m, it["q"], area_override or it["area"], hp, gold_docs=it["gold_docs"], keywords=it["keywords"])
        ctx = "\n".join(c["text"] for c in r["context"]) + "\n" + "\n".join(r["facts"])
        faith = judge_faithful(it["q"], ctx, r["answer"]) if r["answer"] and not r["blocked"] else None
        k = r["kpis"]
        if progress: progress()
        return {"id": it["id"], "type": it["type"], "mode": m, "gold_recall": k["gold_recall"], "retrieval_hit": k["gold_recall"] == 1.0,
                "completeness": k["answer_completeness"], "answer_correct": k["answer_completeness"] == 1.0,
                "faithfulness_judge": faith, "faithfulness_proxy": k["faithfulness"], "latency_ms": r["total_ms"],
                "stage_ms": r["stage_ms"], "blocked": r["blocked"], "error": r["error"]}
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, jobs))
    out["per_question"] = rows
    for m in ("hybrid", "graph"):
        agg = {}
        for typ in ("single", "multi"):
            rs = [r for r in rows if r["mode"] == m and r["type"] == typ]
            f = [r["faithfulness_judge"] for r in rs if r["faithfulness_judge"] is not None]
            agg[typ] = {"n": len(rs), "retrieval_hit_rate": float(np.mean([r["retrieval_hit"] for r in rs])),
                        "mean_gold_recall": float(np.mean([r["gold_recall"] for r in rs])),
                        "answer_accuracy": float(np.mean([r["answer_correct"] for r in rs])),
                        "mean_completeness": float(np.mean([r["completeness"] for r in rs])),
                        "faithfulness": float(np.mean(f)) if f else None}
        lat = [r["latency_ms"] for r in rows if r["mode"] == m]
        stages: dict[str, list] = {}
        for r in rows:
            if r["mode"] == m:
                for k, v in r["stage_ms"].items(): stages.setdefault(k, []).append(v)
        agg["latency_ms"] = {"p50": pct(lat, 50), "p95": pct(lat, 95)}
        agg["stage_p50_ms"] = {k: pct(v, 50) for k, v in stages.items()}
        out["modes"][m] = agg
    ing = pipes.kb.stats
    for m in out["modes"]:
        a = out["modes"][m]
        a["matrix"] = {"exact_lookup": label(a["single"]["answer_accuracy"], "acc"),
                       "multi_hop": label(a["multi"]["answer_accuracy"], "acc"),
                       "latency": label(a["latency_ms"]["p50"], "lat"),
                       "ingestion": "Low" if m == "hybrid" else "High"}
    out["ingestion"] = {"hybrid_index_seconds": ing.get("hybrid_index_seconds"), "graph_index_seconds": ing.get("graph_index_seconds"),
                        "overhead_ratio": ing.get("ingestion_overhead_ratio"), "llm_extraction_calls": ing.get("llm_extraction_calls"),
                        "graph_nodes": ing.get("nodes"), "graph_edges": ing.get("edges"), "chunks": ing.get("chunks")}
    out["hyperparameters"] = hp
    out["timestamp"] = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(out, indent=1, default=float))
    return out
