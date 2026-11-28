"""Retrieval metrics, WER, percentiles and live stats."""
from __future__ import annotations
import json, math, threading, time
from pathlib import Path
from .config import ROOT

STATS_PATH = ROOT / "logs" / "live_stats.json"


def recall_at_k(rel_flags: list[bool], k: int) -> float:
    return 1.0 if any(rel_flags[:k]) else 0.0


def mrr_at_k(rel_flags: list[bool], k: int = 10) -> float:
    for i, r in enumerate(rel_flags[:k], 1):
        if r:
            return 1.0 / i
    return 0.0


def ndcg_at_k(rel_flags: list[bool], k: int = 5) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(rel_flags[:k], 1) if r)
    n_rel = min(sum(rel_flags), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, n_rel + 1))
    return dcg / idcg if idcg else 0.0


def percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100
    f, c = math.floor(k), math.ceil(k)
    return s[f] + (s[c] - s[f]) * (k - f)


def wer(ref: str, hyp: str) -> float:
    import jiwer
    norm = lambda t: " ".join(__import__("re").sub(r"[^\w\s.\-]", "", t.lower()).split())
    return jiwer.wer(norm(ref), norm(hyp))


class LiveStats:
    """Thread-safe rolling request stats; persisted (contains no question text)."""
    def __init__(self, path: Path = STATS_PATH, keep: int = 500):
        self.path, self.keep, self.lock = path, keep, threading.Lock()
        self.records: list[dict] = []
        self.feedback = {"up": 0, "down": 0}
        self.asr: list[float] = []

    def record(self, **r):
        with self.lock:
            self.records.append({"t": time.time(), **r})
            self.records = self.records[-self.keep:]
            self._save()

    def add_feedback(self, up: bool):
        with self.lock:
            self.feedback["up" if up else "down"] += 1
            self._save()

    def _save(self):
        try:
            self.path.parent.mkdir(exist_ok=True)
            self.path.write_text(json.dumps({"records": self.records, "feedback": self.feedback}))
        except OSError:
            pass

    def summary(self) -> dict:
        with self.lock:
            rs = list(self.records)
            fb = dict(self.feedback)
        def col(k):
            return [r[k] for r in rs if r.get(k) is not None]
        n = len(rs)
        stages = {}
        for st in ("dense_ms", "bm25_ms", "fusion_ms", "rerank_ms", "llm_ms", "total_ms", "ttft_ms", "evidence_ms"):
            v = col(st)
            stages[st] = {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)}
        tot = fb["up"] + fb["down"]
        return {"requests": n, "stages": stages,
                "abstained": sum(1 for r in rs if r.get("abstained")),
                "emergencies": sum(1 for r in rs if r.get("emergency")),
                "refusals": sum(1 for r in rs if r.get("refused")),
                "escalations": sum(1 for r in rs if r.get("escalated")),
                "escalation_rate": (sum(1 for r in rs if r.get("escalated")) / n) if n else None,
                "feedback": fb, "thumbs_up_rate": fb["up"] / tot if tot else None,
                "total_cost_usd": sum(col("cost") or [0]),
                "prompt_tokens": sum(col("prompt_tokens") or [0]),
                "completion_tokens": sum(col("completion_tokens") or [0])}
