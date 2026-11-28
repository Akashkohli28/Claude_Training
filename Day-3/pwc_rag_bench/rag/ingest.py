"""STEP 1 - Data format & ingestion (PDF / DOCX / TXT / MD / JSON / CSV) with provenance metadata."""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Doc:
    text: str
    source: str                       # file name
    practice_area: str = ""
    page: int | None = None
    meta: dict = field(default_factory=dict)


def _pdf(data: bytes, name: str) -> list[Doc]:
    # UnstructuredPDFLoader needs heavy system deps; pypdf is the portable default and
    # we use Unstructured only when it is installed.
    try:
        from langchain_community.document_loaders import UnstructuredPDFLoader  # type: ignore
        import tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(data)
            path = f.name
        try:
            return [Doc(d.page_content, name, page=d.metadata.get("page"))
                    for d in UnstructuredPDFLoader(path).load()]
        finally:
            os.unlink(path)
    except Exception:
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        return [Doc(p.extract_text() or "", name, page=i + 1) for i, p in enumerate(r.pages)]


def _docx(data: bytes, name: str) -> list[Doc]:
    import docx
    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return [Doc("\n".join(parts), name)]


def _json(data: bytes, name: str) -> list[Doc]:
    obj = json.loads(data.decode("utf-8", "ignore"))
    rows = obj if isinstance(obj, list) else [obj]
    return [Doc("; ".join(f"{k}: {v}" for k, v in r.items()) if isinstance(r, dict) else str(r), name)
            for r in rows]


def _csv(data: bytes, name: str) -> list[Doc]:
    rd = csv.DictReader(io.StringIO(data.decode("utf-8", "ignore")))
    return [Doc("; ".join(f"{k}: {v}" for k, v in r.items()), name) for r in rd]


def load_bytes(data: bytes, name: str, practice_area: str = "") -> list[Doc]:
    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        docs = _pdf(data, name)
    elif ext == ".docx":
        docs = _docx(data, name)
    elif ext == ".json":
        docs = _json(data, name)
    elif ext == ".csv":
        docs = _csv(data, name)
    elif ext in (".txt", ".md"):
        docs = [Doc(data.decode("utf-8", "ignore"), name)]
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    for d in docs:
        d.practice_area = practice_area
    return [d for d in docs if d.text.strip()]


def load_dir(path: str | Path, practice_area: str = "") -> list[Doc]:
    out: list[Doc] = []
    for p in sorted(Path(path).glob("*")):
        if p.is_file():
            out += load_bytes(p.read_bytes(), p.name, practice_area)
    return out
