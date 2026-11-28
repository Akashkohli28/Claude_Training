"""BM25 Okapi index, pickled, ids aligned with Chroma ids."""
from __future__ import annotations
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from .config import ROOT
from .tokenize import tokenizer_from_cfg

BM25_PATH = ROOT / "chroma_data" / "bm25.pkl"


class BM25Index:
    def __init__(self, ids, metas, tokens, k1, b):
        self.ids, self.metas = ids, metas
        self.k1, self.b = k1, b
        self.bm25 = BM25Okapi(tokens, k1=k1, b=b)

    @classmethod
    def build(cls, chunks, cfg):
        tok = tokenizer_from_cfg(cfg)
        return cls([c.id for c in chunks], [c.meta for c in chunks],
                   [tok(c.text) for c in chunks], cfg["bm25"]["k1"], cfg["bm25"]["b"])

    def __len__(self):
        return len(self.ids)

    def search(self, query: str, cfg: dict, k: int, where: dict | None = None):
        q = tokenizer_from_cfg(cfg)(query)
        scores = self.bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if where and any(self.metas[i].get(f) != v for f, v in where.items()):
                continue  # post-filter on metadata
            out.append((self.ids[i], float(scores[i])))
            if len(out) >= k:
                break
        return out

    def save(self, path: Path = BM25_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path = BM25_PATH) -> "BM25Index":
        with open(path, "rb") as f:
            return pickle.load(f)
