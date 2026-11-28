"""Stage 6 - Vector database & persistence: FAISS+SQLite, ChromaDB, Qdrant.

Every backend supports native metadata filtering (therapeutic_area / doc_type / batch_lot /
protocol_id), payload retrieval, a full reload from disk, and an ATOMIC rebuild: the new
collection is built on the side and swapped in only when complete, so a failed rebuild leaves
the previous collection untouched.
"""
from __future__ import annotations

import shutil
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

import faiss
import numpy as np

from .config import FILTER_KEYS, STORE_DIR
from .models import Chunk

_UPPER = {"protocol_id", "batch_lot"}


def normalize_filters(filters: dict | None) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, v in (filters or {}).items():
        if k not in FILTER_KEYS or v in (None, "", []):
            continue
        vals = v if isinstance(v, (list, tuple, set)) else [v]
        vals = [str(x).strip() for x in vals if str(x).strip()]
        out[k] = [x.upper() if k in _UPPER else x.lower() for x in vals]
    return out


class VectorStore:
    name = "base"

    def __init__(self, root: Path | None = None):
        self.root = Path(root or STORE_DIR)
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate(chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Reject inconsistent input BEFORE touching any existing collection."""
        if vectors.ndim != 2 or len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but vectors shape {tuple(vectors.shape)}")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("duplicate chunk_id values")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN/inf")

    # interface -----------------------------------------------------------------
    def rebuild(self, chunks: list[Chunk], vectors: np.ndarray) -> dict: ...
    def count(self) -> int: ...
    def filter_ids(self, filters: dict | None) -> set[str] | None: ...
    def get_payloads(self, ids: list[str]) -> dict[str, dict]: ...
    def load_all(self) -> tuple[list[Chunk], np.ndarray]: ...

    @staticmethod
    def _swap(tmp: Path, final: Path) -> None:
        old = final.with_name(final.name + ".old")
        if old.exists():
            shutil.rmtree(old)
        if final.exists():
            final.rename(old)
        try:
            tmp.rename(final)
        except Exception:
            if old.exists():
                old.rename(final)
            raise
        if old.exists():
            shutil.rmtree(old, ignore_errors=True)


# ------------------------------------------------------------------ FAISS + SQLite
class FaissSqliteStore(VectorStore):
    name = "faiss"
    COLS = ("chunk_id", "doc_id", "doc_type", "therapeutic_area", "protocol_id", "batch_lot",
            "effective_date", "section", "text", "token_count", "oversize")

    def __init__(self, root: Path | None = None):
        super().__init__(root)
        self.dir = self.root / "faiss"

    def _db(self) -> Path:
        return self.dir / "meta.sqlite"

    def rebuild(self, chunks, vectors):
        self._validate(chunks, vectors)
        t0 = time.perf_counter()
        tmp = self.root / "faiss.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        try:
            with closing(sqlite3.connect(tmp / "meta.sqlite")) as conn:
                with conn:
                    conn.execute(
                        "CREATE TABLE chunks (ord INTEGER, chunk_id TEXT PRIMARY KEY, doc_id TEXT, doc_type TEXT,"
                        " therapeutic_area TEXT, protocol_id TEXT, batch_lot TEXT, effective_date TEXT,"
                        " section TEXT, text TEXT, token_count INTEGER, oversize INTEGER)"
                    )
                    for col in ("doc_type", "therapeutic_area", "protocol_id", "batch_lot"):
                        conn.execute(f"CREATE INDEX idx_{col} ON chunks({col})")
                    conn.executemany(
                        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        [(i, c.chunk_id, *[c.payload()[k] if k != "chunk_id" else None for k in self.COLS[1:]]) for i, c in enumerate(chunks)],
                    )
            if len(chunks):
                idx = faiss.IndexFlatIP(vectors.shape[1])
                idx.add(np.ascontiguousarray(vectors, dtype=np.float32))
                faiss.write_index(idx, str(tmp / "vectors.faiss"))
            self._swap(tmp, self.dir)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return {"backend": "faiss+sqlite", "count": len(chunks), "path": str(self.dir),
                "rebuild_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def count(self):
        if not self._db().exists():
            return 0
        with closing(sqlite3.connect(self._db())) as conn:
            return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def filter_ids(self, filters):
        f = normalize_filters(filters)
        if not f or not self._db().exists():
            return None
        clauses, params = [], []
        for k, vals in f.items():  # k is whitelisted by normalize_filters
            clauses.append(f"{k} IN ({','.join('?' * len(vals))})")
            params.extend(vals)
        with closing(sqlite3.connect(self._db())) as conn:
            rows = conn.execute("SELECT chunk_id FROM chunks WHERE " + " AND ".join(clauses), params).fetchall()
        return {r[0] for r in rows}

    def get_payloads(self, ids):
        if not ids or not self._db().exists():
            return {}
        out = {}
        with closing(sqlite3.connect(self._db())) as conn:
            conn.row_factory = sqlite3.Row
            for i in range(0, len(ids), 500):
                part = ids[i:i + 500]
                rows = conn.execute(
                    f"SELECT * FROM chunks WHERE chunk_id IN ({','.join('?' * len(part))})", part
                ).fetchall()
                for r in rows:
                    d = dict(r)
                    d.pop("ord", None)
                    d["oversize"] = bool(d["oversize"])
                    out[d.pop("chunk_id")] = d
        return out

    def load_all(self):
        if not self._db().exists():
            return [], np.zeros((0, 1), np.float32)
        with closing(sqlite3.connect(self._db())) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM chunks ORDER BY ord").fetchall()
        chunks = []
        for r in rows:
            d = dict(r)
            cid = d.pop("chunk_id")
            d.pop("ord")
            chunks.append(Chunk.from_payload(cid, d))
        vf = self.dir / "vectors.faiss"
        vecs = faiss.read_index(str(vf)).reconstruct_n(0, len(chunks)) if chunks and vf.exists() else np.zeros((0, 1), np.float32)
        return chunks, vecs


# ------------------------------------------------------------------ ChromaDB
class ChromaStore(VectorStore):
    name = "chroma"
    LIVE, TMP, OLD = "chunks", "chunks_tmp", "chunks_old"

    def __init__(self, root: Path | None = None):
        super().__init__(root)
        import chromadb

        self.client = chromadb.PersistentClient(path=str(self.root / "chroma"))

    def _col(self, name):
        try:
            return self.client.get_collection(name)
        except Exception:
            return None

    def _drop(self, name):
        try:
            self.client.delete_collection(name)
        except Exception:
            pass

    def rebuild(self, chunks, vectors):
        self._validate(chunks, vectors)
        t0 = time.perf_counter()
        self._drop(self.TMP)
        self._drop(self.OLD)
        try:
            tmp = self.client.create_collection(self.TMP)
            for i in range(0, len(chunks), 200):
                part = chunks[i:i + 200]
                metas = []
                for j, c in enumerate(part):
                    p = c.payload()
                    p.pop("text")
                    p["ord"] = i + j
                    metas.append(p)
                tmp.add(
                    ids=[c.chunk_id for c in part],
                    embeddings=vectors[i:i + 200].tolist(),
                    documents=[c.text for c in part],
                    metadatas=metas,
                )
            live = self._col(self.LIVE)
            if live is not None:
                live.modify(name=self.OLD)
            try:
                tmp.modify(name=self.LIVE)
            except Exception:
                old = self._col(self.OLD)
                if old is not None:
                    old.modify(name=self.LIVE)
                raise
            self._drop(self.OLD)
        except Exception:
            self._drop(self.TMP)
            raise
        return {"backend": "chromadb", "count": len(chunks), "path": str(self.root / "chroma"),
                "rebuild_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def count(self):
        col = self._col(self.LIVE)
        return col.count() if col is not None else 0

    def filter_ids(self, filters):
        f = normalize_filters(filters)
        col = self._col(self.LIVE)
        if not f or col is None:
            return None
        conds = [{k: {"$in": vals}} for k, vals in f.items()]
        where = conds[0] if len(conds) == 1 else {"$and": conds}
        return set(col.get(where=where, include=[])["ids"])

    def get_payloads(self, ids):
        col = self._col(self.LIVE)
        if not ids or col is None:
            return {}
        res = col.get(ids=list(ids), include=["documents", "metadatas"])
        out = {}
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
            d = dict(meta)
            d.pop("ord", None)
            d["text"] = doc
            out[cid] = d
        return out

    def load_all(self):
        col = self._col(self.LIVE)
        if col is None or col.count() == 0:
            return [], np.zeros((0, 1), np.float32)
        res = col.get(include=["documents", "metadatas", "embeddings"])
        order = sorted(range(len(res["ids"])), key=lambda i: res["metadatas"][i].get("ord", 0))
        chunks, vecs = [], []
        for i in order:
            d = dict(res["metadatas"][i])
            d.pop("ord", None)
            d["text"] = res["documents"][i]
            chunks.append(Chunk.from_payload(res["ids"][i], d))
            vecs.append(np.asarray(res["embeddings"][i], dtype=np.float32))
        return chunks, np.vstack(vecs)


# ------------------------------------------------------------------ Qdrant (local disk)
class QdrantStore(VectorStore):
    name = "qdrant"
    COLLECTION = "chunks"

    def __init__(self, root: Path | None = None):
        super().__init__(root)
        self.dir = self.root / "qdrant"

    def _open(self, path: Path | None = None):
        from qdrant_client import QdrantClient

        return QdrantClient(path=str(path or self.dir))

    @staticmethod
    def _pid(chunk_id: str) -> str:
        return str(uuid.UUID(hex=chunk_id))

    def rebuild(self, chunks, vectors):
        from qdrant_client.models import Distance, PointStruct, VectorParams

        self._validate(chunks, vectors)
        t0 = time.perf_counter()
        tmp = self.root / "qdrant.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        client = self._open(tmp)
        try:
            if len(chunks):
                client.create_collection(
                    self.COLLECTION, vectors_config=VectorParams(size=int(vectors.shape[1]), distance=Distance.COSINE)
                )
                for i in range(0, len(chunks), 200):
                    part = chunks[i:i + 200]
                    client.upsert(
                        self.COLLECTION,
                        points=[
                            PointStruct(
                                id=self._pid(c.chunk_id),
                                vector=vectors[i + j].tolist(),
                                payload={**c.payload(), "chunk_id": c.chunk_id, "ord": i + j},
                            )
                            for j, c in enumerate(part)
                        ],
                    )
        except Exception:
            client.close()
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        client.close()
        try:
            self._swap(tmp, self.dir)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return {"backend": "qdrant(local disk)", "count": len(chunks), "path": str(self.dir),
                "rebuild_ms": round((time.perf_counter() - t0) * 1000, 1)}

    def _has(self, client) -> bool:
        return client.collection_exists(self.COLLECTION)

    def count(self):
        if not self.dir.exists():
            return 0
        client = self._open()
        try:
            return client.count(self.COLLECTION).count if self._has(client) else 0
        finally:
            client.close()

    def filter_ids(self, filters):
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        f = normalize_filters(filters)
        if not f or not self.dir.exists():
            return None
        client = self._open()
        try:
            if not self._has(client):
                return set()
            flt = Filter(must=[FieldCondition(key=k, match=MatchAny(any=v)) for k, v in f.items()])
            ids, offset = set(), None
            while True:
                pts, offset = client.scroll(self.COLLECTION, scroll_filter=flt, limit=500, offset=offset,
                                            with_payload=["chunk_id"], with_vectors=False)
                ids.update(p.payload["chunk_id"] for p in pts)
                if offset is None:
                    break
            return ids
        finally:
            client.close()

    def get_payloads(self, ids):
        if not ids or not self.dir.exists():
            return {}
        client = self._open()
        try:
            if not self._has(client):
                return {}
            pts = client.retrieve(self.COLLECTION, ids=[self._pid(i) for i in ids], with_payload=True)
            out = {}
            for p in pts:
                d = dict(p.payload)
                d.pop("ord", None)
                out[d.pop("chunk_id")] = d
            return out
        finally:
            client.close()

    def load_all(self):
        if not self.dir.exists():
            return [], np.zeros((0, 1), np.float32)
        client = self._open()
        try:
            if not self._has(client):
                return [], np.zeros((0, 1), np.float32)
            rows, offset = [], None
            while True:
                pts, offset = client.scroll(self.COLLECTION, limit=500, offset=offset, with_payload=True, with_vectors=True)
                rows.extend(pts)
                if offset is None:
                    break
            rows.sort(key=lambda p: p.payload.get("ord", 0))
            chunks = []
            for p in rows:
                d = dict(p.payload)
                d.pop("ord", None)
                chunks.append(Chunk.from_payload(d.pop("chunk_id"), d))
            return chunks, np.vstack([np.asarray(p.vector, dtype=np.float32) for p in rows]) if rows else np.zeros((0, 1), np.float32)
        finally:
            client.close()


def make_store(name: str, root: Path | None = None) -> VectorStore:
    return {"faiss": FaissSqliteStore, "chroma": ChromaStore, "qdrant": QdrantStore}[name](root)
