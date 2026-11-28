"""Stage 1 - Corpora ingestion & normalization.

Loads PDF/DOCX/Markdown/JSON/CSV, strips watermarks and page headers, extracts structured
metadata (protocol_id, therapeutic_area, batch_lot, effective_date) and redacts PHI/PII
BEFORE any chunking happens.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from .config import CORPUS_DIR
from .models import Document
from .redaction import redact

_NOISE = [
    re.compile(r"^\W*(confidential|internal use only|do not distribute|draft)\b[\w\s\-–—,.]*$", re.I),
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*-+\s*\d+\s*-+\s*$"),
]
_HEADER_KV = re.compile(r"^\s*([A-Za-z][A-Za-z ]{2,30}):\s*(.+?)\s*$")
_KEY_ALIASES = {
    "protocol id": "protocol_id",
    "batch lot": "batch_lot",
    "lot": "batch_lot",
    "therapeutic area": "therapeutic_area",
    "effective date": "effective_date",
    "document type": "doc_type_label",
}
_CODE = re.compile(r"^#*\s*([A-Z]{2,}(?:-[A-Z0-9]+)+)\b")
_FOLDERS = {"protocols": "protocol", "sops": "sop", "batch_logs": "batch_log"}


# ----------------------------------------------------------------------------- loaders
def _docx_to_text(path: Path) -> str:
    from docx import Document as Docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Docx(str(path))
    lines: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, doc)
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name or "") if p.style is not None else ""
            if style == "Title":
                lines.append(f"# {text}")
            elif style.startswith("Heading"):
                level = int(style.split()[-1]) if style.split()[-1].isdigit() else 1
                lines.append("#" * level + " " + text)
            elif "List" in style:
                lines.append(f"- {text}")
            else:
                lines.append(text)
            lines.append("")
        elif tag == "tbl":
            rows = [[c.text.strip().replace("|", "/") for c in r.cells] for r in Table(child, doc).rows]
            if rows:
                lines.append("| " + " | ".join(rows[0]) + " |")
                lines.append("|" + "---|" * len(rows[0]))
                lines.extend("| " + " | ".join(r) + " |" for r in rows[1:])
                lines.append("")
    return "\n".join(lines)


def _pdf_to_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)


def _record_to_text(label: str, rec: dict) -> tuple[str, str]:
    rec = dict(rec)
    rec_id = str(rec.pop("id", rec.pop("case_id", rec.pop("record_id", "RECORD"))))
    body = str(rec.pop("text", rec.pop("narrative", rec.pop("description", ""))))
    renames = {"lot": "Batch Lot", "area": "Therapeutic Area", "date": "Effective Date",
               "batch_lot": "Batch Lot", "therapeutic_area": "Therapeutic Area",
               "effective_date": "Effective Date", "onset_date": "Effective Date",
               "protocol_id": "Protocol ID"}
    lines = [f"# {label} {rec_id}"]
    for k, v in rec.items():
        lines.append(f"{renames.get(k, k.replace('_', ' ').title())}: {v}")
    lines.append(f"Document Type: {label}")
    lines += ["", body]
    return rec_id, "\n".join(lines)


def load_raw_documents(corpora: list[str], root: Path | None = None) -> list[Document]:
    root = Path(root or CORPUS_DIR)
    docs: list[Document] = []
    for corpus in corpora:
        folder = root / corpus
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            ext = path.suffix.lower()
            base = _FOLDERS[corpus]
            if ext == ".docx":
                docs.append(Document(path.stem, base, str(path), _docx_to_text(path)))
            elif ext == ".pdf":
                docs.append(Document(path.stem, base, str(path), _pdf_to_text(path)))
            elif ext in (".md", ".txt"):
                docs.append(Document(path.stem, base, str(path), path.read_text(encoding="utf-8")))
            elif ext == ".json":
                records = json.loads(path.read_text(encoding="utf-8"))
                for rec in records if isinstance(records, list) else [records]:
                    rid, text = _record_to_text("Batch Deviation", rec)
                    docs.append(Document(rid, "batch_log", str(path), text))
            elif ext == ".csv":
                with path.open(newline="", encoding="utf-8") as f:
                    for rec in csv.DictReader(f):
                        rid, text = _record_to_text("Safety Case", rec)
                        docs.append(Document(rid, "safety_log", str(path), text))
    return docs


# ----------------------------------------------------------------- normalize + metadata
def strip_noise(text: str) -> tuple[str, int]:
    """Remove watermarks / page headers; collapse blank runs. Returns (text, lines_removed)."""
    kept, removed = [], 0
    for line in text.replace("\r\n", "\n").split("\n"):
        if any(p.match(line.strip()) for p in _NOISE) and len(line.strip()) < 80:
            removed += 1
            continue
        kept.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed


def extract_metadata(text: str, doc_type: str) -> dict:
    meta = {"protocol_id": "", "therapeutic_area": "", "batch_lot": "", "effective_date": ""}
    for line in text.split("\n")[:40]:
        m = _HEADER_KV.match(line)
        if not m:
            continue
        key = _KEY_ALIASES.get(m.group(1).strip().lower())
        if key in meta and not meta[key]:
            meta[key] = m.group(2).strip()
    if not meta["protocol_id"] and doc_type in ("protocol", "safety_log"):
        m = re.search(r"\bPRT-\d{3}\b", text)
        meta["protocol_id"] = m.group(0) if m else ""
    if not meta["batch_lot"] and doc_type == "batch_log":
        m = re.search(r"\bLOT-\d{4}-\d{3}\b", text)
        meta["batch_lot"] = m.group(0) if m else ""
    meta["protocol_id"] = meta["protocol_id"].upper()
    meta["batch_lot"] = meta["batch_lot"].upper()
    meta["therapeutic_area"] = meta["therapeutic_area"].lower()
    meta["doc_type"] = doc_type
    return meta


def _doc_id(doc: Document) -> str:
    for line in doc.text.split("\n")[:5]:
        m = _CODE.match(line.strip())
        if m:
            return m.group(1)
    return doc.doc_id


def ingest(corpora: list[str], root: Path | None = None) -> tuple[list[Document], dict]:
    """Stage 1: load -> strip noise -> extract metadata -> redact. Returns (docs, trace)."""
    raw = load_raw_documents(corpora, root)
    out: list[Document] = []
    removed_total = 0
    redactions: dict = {}
    by_type: dict = {}
    for d in raw:
        text, removed = strip_noise(d.text)
        removed_total += removed
        meta = extract_metadata(text, d.doc_type)
        red = redact(text)  # redact BEFORE chunking
        for k, v in red.counts.items():
            redactions[k] = redactions.get(k, 0) + v
        by_type[d.doc_type] = by_type.get(d.doc_type, 0) + 1
        out.append(Document(_doc_id(Document(d.doc_id, d.doc_type, d.source, text)), d.doc_type, d.source, red.text, meta))
    sample = next((o for o in out if o.doc_type == "protocol"), out[0] if out else None)
    trace = {
        "documents": len(out),
        "by_type": by_type,
        "noise_lines_removed": removed_total,
        "redactions": redactions,
        "sample_doc_id": sample.doc_id if sample else "",
        "sample_metadata": sample.metadata if sample else {},
        "sample_text": (sample.text[:1500] if sample else ""),
    }
    return out, trace
