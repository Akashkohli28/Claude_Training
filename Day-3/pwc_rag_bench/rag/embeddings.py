"""STEP 4 - Multi-modal embeddings.

* Text: BAAI/bge-large-en-v1.5 (1024-d) via sentence-transformers when installed and loadable;
  otherwise a deterministic 1024-d hashed uni+bigram TF embedding (no download needed).
* Graph: Node2Vec-style structural embeddings: biased-free random walks -> skip-gram co-occurrence
  -> PPMI -> truncated SVD (the matrix-factorisation view of skip-gram), pure numpy/networkx.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from functools import lru_cache

import numpy as np

DIM = 1024
_tok = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def _bge():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer("BAAI/bge-large-en-v1.5")
    except Exception:
        return None


def embedder_name() -> str:
    return "BAAI/bge-large-en-v1.5" if _bge() is not None else "hashed-1024 (offline fallback)"


def _hash_embed(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    toks = _tok.findall(text.lower())
    grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    for g in grams:
        h = int.from_bytes(hashlib.md5(g.encode()).digest()[:8], "little")
        v[h % DIM] += (1.0 if (h >> 63) & 1 else -1.0) * (1 + math.log1p(1))
    n = np.linalg.norm(v)
    return v / n if n else v


def embed_texts(texts: list[str], is_query: bool = False) -> np.ndarray:
    m = _bge()
    if m is not None:
        pre = "Represent this sentence for searching relevant passages: " if is_query else ""
        return np.asarray(m.encode([pre + t for t in texts], normalize_embeddings=True), dtype=np.float32)
    return np.stack([_hash_embed(t) for t in texts]) if texts else np.zeros((0, DIM), np.float32)


def node2vec_embeddings(G, dim: int = 32, walks: int = 10, length: int = 12, window: int = 3, seed: int = 7) -> dict:
    nodes = list(G.nodes)
    if not nodes:
        return {}
    rng = random.Random(seed)
    ix = {n: i for i, n in enumerate(nodes)}
    C = np.zeros((len(nodes), len(nodes)), dtype=np.float64)
    ug = G.to_undirected()
    for n in nodes:
        for _ in range(walks):
            walk = [n]
            while len(walk) < length:
                nb = list(ug.neighbors(walk[-1]))
                if not nb:
                    break
                walk.append(rng.choice(nb))
            for i, a in enumerate(walk):
                for b in walk[max(0, i - window): i + window + 1]:
                    if a != b:
                        C[ix[a], ix[b]] += 1
    tot = C.sum() or 1.0
    pr, pc = C.sum(1, keepdims=True) / tot, C.sum(0, keepdims=True) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(np.log((C / tot) / (pr @ pc + 1e-12) + 1e-12), 0)
    ppmi = np.nan_to_num(ppmi)
    d = min(dim, len(nodes))
    U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
    E = U[:, :d] * np.sqrt(S[:d])
    return {n: E[ix[n]].astype(np.float32) for n in nodes}
