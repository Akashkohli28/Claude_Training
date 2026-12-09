"""Semantic retrieval over the knowledge base (embeddings + FAISS, TF-IDF fallback)."""
import json

import numpy as np

from . import config


def load_knowledge_base(path=None):
    path = path or config.DATA_DIR / "knowledge_base.json"
    with open(path, encoding="utf-8") as f:
        docs = json.load(f)
    for d in docs:
        missing = {"id", "title", "category", "text"} - d.keys()
        if missing:
            raise ValueError(f"Knowledge-base entry {d.get('id')} missing fields: {missing}")
    return docs


class Retriever:
    def __init__(self, docs, backend=None):
        self.docs = docs
        backend = (backend or config.RETRIEVER_BACKEND).lower()
        self.backend = "tfidf"
        if backend == "embeddings":
            try:
                self._init_embeddings()
                self.backend = "embeddings"
            except Exception as e:  # missing package, offline model download, etc.
                print(f"[warning] embeddings unavailable ({e}); using TF-IDF.")
        if self.backend == "tfidf":
            self._init_tfidf()

    def _init_embeddings(self):
        import faiss
        from sentence_transformers import SentenceTransformer

        self._embedder = SentenceTransformer(config.EMBEDDING_MODEL)
        vecs = self._embedder.encode(
            [d["text"] for d in self.docs], normalize_embeddings=True, show_progress_bar=False
        )
        self._index = faiss.IndexFlatIP(vecs.shape[1])
        self._index.add(np.asarray(vecs, dtype="float32"))

    def _init_tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._matrix = self._vectorizer.fit_transform([d["text"] for d in self.docs])

    def search(self, query, k=config.TOP_K):
        if self.backend == "embeddings":
            q = self._embedder.encode([query], normalize_embeddings=True).astype("float32")
            scores, idxs = self._index.search(q, k)
            pairs = [(int(i), float(s)) for s, i in zip(scores[0], idxs[0]) if i != -1]
        else:
            from sklearn.metrics.pairwise import cosine_similarity

            sims = cosine_similarity(self._vectorizer.transform([query]), self._matrix)[0]
            pairs = [(int(i), float(sims[i])) for i in sims.argsort()[::-1][:k]]
        return [{"doc": self.docs[i], "score": s} for i, s in pairs]
