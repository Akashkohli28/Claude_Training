"""Dense embeddings (local bge) + token counting with the model's own tokenizer."""
from __future__ import annotations
import threading
import numpy as np

_models: dict[str, object] = {}
_lock = threading.Lock()


def _get(name: str):
    with _lock:
        if name not in _models:
            from sentence_transformers import SentenceTransformer
            _models[name] = SentenceTransformer(name)
        return _models[name]


class Embedder:
    def __init__(self, cfg: dict):
        self.name = cfg["dense"]["embedding_model"]
        self.query_instruction = cfg["dense"]["query_instruction"]

    @property
    def model(self):
        return _get(self.name)

    def encode_docs(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False)

    def encode_query(self, q: str) -> np.ndarray:
        return self.model.encode([self.query_instruction + q], normalize_embeddings=True,
                                 show_progress_bar=False)[0]

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=False))
