"""Stage 4 - Embedding generation. All dense vectors are L2-normalized; embeddings are cached
by chunk_hash so identical text is never embedded (or paid for) twice."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import CACHE_DIR
from .hashing import HashingEmbedder, l2_normalize
from .models import Chunk

OPENROUTER_EMBED_MODEL = "openai/text-embedding-3-small"
LOCAL_MODELS = ["BAAI/bge-large-en-v1.5", "BAAI/bge-small-en-v1.5"]
_BATCH = 64


@lru_cache(maxsize=2)
def _load_fastembed(model_name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name)


class EmbeddingStage:
    def __init__(self, option: str = "local_bge", client=None, cache_dir: Path | None = None):
        self.option = option
        self.client = client
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.cache: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0
        self.api_calls = 0
        self._local = None
        self._hash = None
        self.backend = ""
        self.fallback = False
        self.dim = 0
        self._init_backend()
        self._load_cache()

    # ------------------------------------------------------------------ backend setup
    def _init_backend(self) -> None:
        if self.option == "openrouter":
            self.backend = OPENROUTER_EMBED_MODEL
            return
        for name in LOCAL_MODELS:
            try:
                self._local = _load_fastembed(name)
                self.backend = name
                self.fallback = name != LOCAL_MODELS[0]
                return
            except Exception:
                continue
        self._hash = HashingEmbedder()
        self.backend = self._hash.name
        self.fallback = True

    def _embed_raw(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if self.option == "openrouter":
            if self.client is None or not self.client.has_key:
                from ..openrouter_client import MissingAPIKeyError

                raise MissingAPIKeyError("OpenRouter API key is missing; embedding call halted.")
            rows: list = []
            for i in range(0, len(texts), _BATCH):
                rows.extend(self.client.embeddings(OPENROUTER_EMBED_MODEL, texts[i:i + _BATCH]))
                self.api_calls += 1
            return np.asarray(rows, dtype=np.float32)
        if self._local is not None:
            gen = self._local.query_embed(texts) if is_query else self._local.embed(texts)
            return np.asarray(list(gen), dtype=np.float32)
        return self._hash.embed(texts)

    # ------------------------------------------------------------------ cache
    def _cache_file(self) -> Path:
        return self.cache_dir / f"emb_{re.sub(r'[^A-Za-z0-9]+', '_', self.backend)}.npz"

    def _load_cache(self) -> None:
        f = self._cache_file()
        if f.exists():
            try:
                with np.load(f, allow_pickle=False) as z:
                    self.cache = {k: v for k, v in zip(z["keys"].tolist(), z["vecs"])}
            except Exception:
                self.cache = {}

    def _save_cache(self) -> None:
        if not self.cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        keys = np.array(list(self.cache.keys()))
        vecs = np.vstack(list(self.cache.values())).astype(np.float32)
        tmp = self._cache_file().with_suffix(".tmp.npz")
        np.savez_compressed(tmp, keys=keys, vecs=vecs)
        tmp.replace(self._cache_file())

    # ------------------------------------------------------------------ public API
    def embed_chunks(self, chunks: list[Chunk]) -> tuple[np.ndarray, dict]:
        self.hits = self.misses = 0
        missing = [c for c in chunks if c.chunk_id not in self.cache]
        self.hits = len(chunks) - len(missing)
        self.misses = len(missing)
        if missing:
            vecs = l2_normalize(self._embed_raw([c.text for c in missing]))
            for c, v in zip(missing, vecs):
                self.cache[c.chunk_id] = v
            self._save_cache()
        mat = l2_normalize(np.vstack([self.cache[c.chunk_id] for c in chunks])) if chunks else np.zeros((0, 1), np.float32)
        self.dim = int(mat.shape[1]) if len(chunks) else 0
        norms = np.linalg.norm(mat, axis=1) if len(chunks) else np.array([1.0])
        return mat, {
            "backend": self.backend,
            "option": self.option,
            "fallback_model": self.fallback,
            "dim": self.dim,
            "vectors": int(mat.shape[0]),
            "cache_hits": self.hits,
            "cache_misses": self.misses,
            "api_calls": self.api_calls,
            "norm_min": float(norms.min()),
            "norm_max": float(norms.max()),
            "sparse_bm25": self.option == "hybrid",
        }

    def embed_query(self, text: str) -> np.ndarray:
        return l2_normalize(self._embed_raw([text], is_query=True))[0]
