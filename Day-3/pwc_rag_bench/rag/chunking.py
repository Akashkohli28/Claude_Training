"""STEP 2/3 - Clause-aware chunking and sub-word token counting.

Token counting uses the HuggingFace tokenizer for BAAI/bge-large-en-v1.5 when it can be loaded
(offline cache or network); otherwise a whitespace/punctuation approximation is used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from .ingest import Doc

# A legal clause boundary: "Section 12.", "Rule 3(1)", "Clause 4.2", "Article 5", "1.", "(a)" at line start
CLAUSE_RE = re.compile(r"(?m)^(?=\s*(?:Section|Sec\.|Rule|Clause|Article|Regulation|Schedule|Para(?:graph)?)\s+[\dA-Z])")


@lru_cache(maxsize=1)
def _hf_tokenizer():
    try:
        from transformers import AutoTokenizer  # type: ignore
        return AutoTokenizer.from_pretrained("BAAI/bge-large-en-v1.5", local_files_only=False)
    except Exception:
        return None


_TOK_RE = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    tk = _hf_tokenizer()
    if tk is not None:
        return len(tk.encode(text, add_special_tokens=False))
    return len(_TOK_RE.findall(text))


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    practice_area: str
    page: int | None
    idx: int


def _clauses(text: str) -> list[str]:
    parts = [p.strip() for p in CLAUSE_RE.split(text) if p.strip()]
    return parts or [text.strip()]


def chunk_docs(docs: list[Doc], size: int = 600, overlap: int = 60) -> list[Chunk]:
    """Pack whole clauses into chunks <= size tokens. A clause is only split (recursively on
    sentences) when it alone exceeds `size`. Overlap is carried as trailing sentences."""
    chunks: list[Chunk] = []
    for d in docs:
        units: list[str] = []
        for cl in _clauses(d.text):
            if count_tokens(cl) <= size:
                units.append(cl)
            else:  # oversized clause: split on sentences
                units += [s for s in re.split(r"(?<=[.;])\s+", cl) if s.strip()]
        buf: list[str] = []
        n = 0
        k = 0

        def flush():
            nonlocal buf, n, k
            if not buf:
                return
            chunks.append(Chunk(f"{d.source}#{k}", "\n".join(buf), d.source, d.practice_area, d.page, k))
            k += 1
            # carry overlap
            tail: list[str] = []
            t = 0
            for u in reversed(buf):
                c = count_tokens(u)
                if t + c > overlap:
                    break
                tail.insert(0, u)
                t += c
            buf, n = tail, t

        for u in units:
            c = count_tokens(u)
            if n + c > size and buf:
                flush()
            buf.append(u)
            n += c
        if buf and (len(buf) > 0):
            # avoid emitting a chunk that is purely overlap already emitted
            if not (chunks and chunks[-1].source == d.source and buf == chunks[-1].text.split("\n")[-len(buf):]):
                flush()
    return chunks
