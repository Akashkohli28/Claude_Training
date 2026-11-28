"""Ingest data/raw -> processed JSONL -> Chroma + BM25."""
from __future__ import annotations
import json, time
from pathlib import Path
from .chunking import Chunk, chunk_markdown, chunk_faq
from .config import ROOT
from .embed import Embedder
from .bm25 import BM25Index
from . import store


def _to_markdown(path: Path) -> str:
    if path.suffix == ".pdf":
        try:
            from docling.document_converter import DocumentConverter
            return DocumentConverter().convert(str(path)).document.export_to_markdown()
        except Exception:
            from pypdf import PdfReader
            return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    if path.suffix in (".docx", ".html", ".htm"):
        from docling.document_converter import DocumentConverter
        return DocumentConverter().convert(str(path)).document.export_to_markdown()
    return path.read_text()


def load_chunks(raw_dir: Path, cfg: dict, emb: Embedder) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in sorted(raw_dir.iterdir()):
        if p.suffix == ".json":
            chunks += chunk_faq(json.loads(p.read_text()))
        elif p.suffix in (".md", ".pdf", ".docx", ".html", ".htm"):
            fb = {"doc_id": p.stem, "title": p.stem.replace("_", " ").title(), "source": p.name}
            chunks += chunk_markdown(_to_markdown(p), emb.count_tokens, cfg, fb)
    for c in chunks:
        c.meta.setdefault("source", c.doc_id)
    return chunks


def ingest(raw_dir: Path, cfg: dict, processed_dir: Path | None = None, chroma_path=None) -> dict:
    t0 = time.perf_counter()
    emb = Embedder(cfg)
    chunks = load_chunks(Path(raw_dir), cfg, emb)
    processed = Path(processed_dir or ROOT / "data" / "processed")
    processed.mkdir(parents=True, exist_ok=True)
    with open(processed / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps({"id": c.id, "doc_id": c.doc_id, "section": c.section,
                                "text": c.text, "meta": c.meta}) + "\n")
    t1 = time.perf_counter()
    vecs = emb.encode_docs([c.text for c in chunks])
    t2 = time.perf_counter()
    col = store.reset_collection(cfg, chroma_path)
    col.add(ids=[c.id for c in chunks], embeddings=vecs.tolist(),
            documents=[c.text for c in chunks], metadatas=[c.meta for c in chunks])
    BM25Index.build(chunks, cfg).save()
    total = time.perf_counter() - t0
    return {"chunks": len(chunks), "chroma_count": col.count(),
            "bm25_count": len(BM25Index.load()),
            "docs": len({c.doc_id for c in chunks}),
            "ingest_seconds": round(total, 2),
            "embed_items_per_sec": round(len(chunks) / max(t2 - t1, 1e-9), 1),
            "chunks_per_sec": round(len(chunks) / max(total, 1e-9), 1)}
