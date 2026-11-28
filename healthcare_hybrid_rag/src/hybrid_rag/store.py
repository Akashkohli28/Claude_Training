"""ChromaDB persistent store with HNSW (cosine)."""
from __future__ import annotations
import chromadb
from .config import ROOT

COLLECTION = "healthcare_kb"


def client(path=None):
    return chromadb.PersistentClient(path=str(path or ROOT / "chroma_data"))


def reset_collection(cfg: dict, path=None):
    c = client(path)
    try:
        c.delete_collection(COLLECTION)
    except Exception:
        pass
    h = cfg["hnsw"]
    return c.create_collection(COLLECTION, configuration={"hnsw": {
        "space": h["space"], "max_neighbors": h["M"],
        "ef_construction": h["construction_ef"], "ef_search": h["search_ef"]}})


def get_collection(path=None):
    return client(path).get_collection(COLLECTION)


def dense_search(col, qvec, k: int, where: dict | None = None) -> list[tuple[str, float]]:
    n = col.count()
    if n == 0:
        return []
    res = col.query(query_embeddings=[qvec.tolist()], n_results=min(k, n), where=where or None)
    # cosine distance -> similarity
    return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]
