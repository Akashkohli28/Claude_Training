"""Reciprocal Rank Fusion with per-retriever weights."""
from __future__ import annotations


def rrf(rankings: dict[str, list[str]], weights: dict[str, float], k: int = 60) -> list[dict]:
    """rankings: name -> ordered ids. Returns [{id, score, ranks:{name: rank|None}}] best first."""
    score: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for r, i in enumerate(ids, start=1):
            score[i] = score.get(i, 0.0) + w / (k + r)
            ranks.setdefault(i, {})[name] = r
    out = [{"id": i, "score": s, "ranks": {n: ranks[i].get(n) for n in rankings}}
           for i, s in score.items()]
    out.sort(key=lambda d: (-d["score"], d["id"]))
    return out
