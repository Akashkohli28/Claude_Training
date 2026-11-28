"""Cross-encoder reranker; scores in [0,1]."""
from __future__ import annotations
import threading

_m: dict[str, object] = {}
_lock = threading.Lock()


def _get(name):
    with _lock:
        if name not in _m:
            from sentence_transformers import CrossEncoder
            _m[name] = CrossEncoder(name)
        return _m[name]


class Reranker:
    def __init__(self, cfg: dict):
        self.name = cfg["rerank"]["reranker_model"]

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        raw = _get(self.name).predict([(query, t) for t in texts], show_progress_bar=False)
        # CrossEncoder (single label) already applies a sigmoid -> scores in [0,1]
        return [float(x) for x in raw]
