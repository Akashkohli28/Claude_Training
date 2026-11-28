"""Deterministic offline hashing embedder.

Used (a) for semantic-breakpoint chunking and (b) as a last-resort fallback when no real
dense model can be loaded. Signed feature hashing over words + clinical synonym tags.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

from .synonyms import synonym_tags

_WORD = re.compile(r"[a-z0-9]+")


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """L2-normalize rows (zero vectors are left as zeros, never divided by zero)."""
    mat = np.asarray(mat, dtype=np.float32)
    single = mat.ndim == 1
    if single:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    out = mat / np.where(norms == 0, 1.0, norms)
    return out[0] if single else out


class HashingEmbedder:
    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        feats = _WORD.findall((text or "").lower()) + synonym_tags(text)
        for f in feats:
            h = zlib.crc32(f.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        return np.sign(v) * np.sqrt(np.abs(v))

    def embed(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.vstack([self._vec(t) for t in texts])) if texts else np.zeros((0, self.dim), np.float32)
