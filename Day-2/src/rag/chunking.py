"""Stage 2 - Chunking strategies (fixed / recursive clinical header / semantic breakpoint).

Invariants (healthcare-rag-architect skill):
  * overlap is 10%-15% of chunk size for overlapping chunkers
  * dosage tables, inclusion/exclusion lists and tolerance tables are ATOMIC (never split)
  * chunk_id is a deterministic content hash
"""
from __future__ import annotations

import hashlib
import re
import statistics
from dataclasses import dataclass, field

from .config import validate_overlap
from .hashing import HashingEmbedder
from .models import Chunk, Document
from .tokenization import count_tokens

CRITICAL_SECTION = re.compile(
    r"criteria|inclusion|exclusion|toleranc|dosage|dosing|dose|acceptance|specification|limit|timeline",
    re.I,
)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*\S)\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+\S")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


@dataclass
class Unit:
    text: str
    tokens: int
    atomic: bool = False
    sep: str = "\n\n"
    heading: bool = False
    section: str = ""
    tail: bool = False        # overlap carried over from the previous chunk
    kind: str = "para"


@dataclass
class RawChunk:
    text: str
    section: str
    oversize: bool
    overlap_tokens: int = 0
    atomic_blocks: list = field(default_factory=list)


def chunk_id_for(doc_id: str, text: str) -> str:
    norm = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(f"{doc_id}\x00{norm}".encode("utf-8")).hexdigest()[:32]


# ------------------------------------------------------------------------------ parsing
def _split_words(text: str, size: int) -> list[str]:
    out, cur, cur_t = [], [], 0
    for w in text.split():
        t = count_tokens(w + " ")
        if cur and cur_t + t > size:
            out.append(" ".join(cur))
            cur, cur_t = [], 0
        cur.append(w)
        cur_t += t
    if cur:
        out.append(" ".join(cur))
    return out


def parse_units(text: str, size: int) -> list[Unit]:
    lines = text.split("\n")
    units: list[Unit] = []
    section = ""
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        h = _HEADING.match(line)
        if h:
            section = h.group(1).strip()
            units.append(Unit(line.strip(), count_tokens(line), True, "\n\n", True, section, kind="heading"))
            i += 1
        elif line.lstrip().startswith("|"):
            block = []
            while i < n and lines[i].lstrip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            t = "\n".join(block)
            units.append(Unit(t, count_tokens(t), True, "\n\n", False, section, kind="table"))
        elif _LIST_ITEM.match(line):
            items = []
            while i < n:
                if _LIST_ITEM.match(lines[i]):
                    items.append(lines[i].strip())
                    i += 1
                elif not lines[i].strip():
                    j = i
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n and _LIST_ITEM.match(lines[j]):
                        i = j
                    else:
                        break
                else:
                    break
            if CRITICAL_SECTION.search(section):
                t = "\n".join(items)
                units.append(Unit(t, count_tokens(t), True, "\n\n", False, section, kind="list"))
            else:
                for k, it in enumerate(items):
                    units.append(Unit(it, count_tokens(it), False, "\n\n" if k == 0 else "\n", False, section, kind="list_item"))
        else:
            para = []
            while i < n and lines[i].strip() and not _HEADING.match(lines[i]) \
                    and not lines[i].lstrip().startswith("|") and not _LIST_ITEM.match(lines[i]):
                para.append(lines[i].strip())
                i += 1
            sentences = _SENT_SPLIT.split(" ".join(para))
            for k, s in enumerate(sentences):
                sep = "\n\n" if k == 0 else " "
                t = count_tokens(s)
                if t > size:
                    for m, piece in enumerate(_split_words(s, size)):
                        units.append(Unit(piece, count_tokens(piece), False, sep if m == 0 else " ", False, section))
                else:
                    units.append(Unit(s, t, False, sep, False, section))
    return units


# ------------------------------------------------------------------------------ packing
def _join(units: list[Unit]) -> str:
    out = ""
    for u in units:
        out += (u.sep if out else "") + u.text
    return out.strip()


def _overlap_tail(prev: list[Unit], overlap: int) -> Unit | None:
    if overlap <= 0:
        return None
    words: list[str] = []
    for u in reversed(prev):
        if u.atomic:
            break
        words = u.text.split() + words
        if count_tokens(" ".join(words)) >= overlap:
            break
    while words and count_tokens(" ".join(words)) > overlap:
        words.pop(0)
    if not words:
        return None
    text = " ".join(words)
    return Unit(text, count_tokens(text), False, " ", False, prev[-1].section, tail=True, kind="overlap")


def _fits(cur: list[Unit], u: Unit, cur_tok: int, size: int) -> bool:
    """Does cur + u stay within the token budget? Exact count when close to the limit."""
    approx = cur_tok + u.tokens
    if approx <= size - 24:
        return True
    if approx > size + 24:
        return False
    return count_tokens(_join(cur + [u])) <= size


def _emit(units: list[Unit], size: int) -> RawChunk:
    content = [u for u in units if not u.tail]
    return RawChunk(
        text=_join(units),
        section=(content[0].section if content else ""),
        oversize=any(u.atomic and not u.heading and u.tokens > size for u in units),
        overlap_tokens=sum(u.tokens for u in units if u.tail),
        atomic_blocks=[u.text for u in units if u.atomic and not u.heading],
    )


def pack(units: list[Unit], size: int, overlap: int) -> list[RawChunk]:
    chunks: list[RawChunk] = []
    cur: list[Unit] = []
    cur_tok = 0
    for u in units:
        if cur and not _fits(cur, u, cur_tok, size):
            if len(cur) == 1 and cur[0].heading:
                pass  # keep a lone heading attached to the block that follows
            else:
                carry = cur.pop() if cur[-1].heading else None
                if any(not x.tail for x in cur):
                    chunks.append(_emit(cur, size))
                    tail = _overlap_tail(cur, overlap)
                else:
                    tail = None
                cur = []
                head = [carry] if carry else []
                if tail and count_tokens(_join([tail] + head + [u])) <= size:
                    cur.append(tail)
                cur.extend(head)
                cur_tok = sum(x.tokens for x in cur)
        cur.append(u)
        cur_tok += u.tokens
    if any(not x.tail for x in cur):
        chunks.append(_emit(cur, size))
    return chunks


def _group_by_section(units: list[Unit]) -> list[list[Unit]]:
    groups: list[list[Unit]] = []
    for u in units:
        if u.heading or not groups:
            groups.append([])
        groups[-1].append(u)
    return groups


def _semantic(units: list[Unit], size: int) -> list[RawChunk]:
    merged: list[Unit] = []
    pending: Unit | None = None
    for u in units:
        if u.heading:
            pending = u if pending is None else Unit(pending.text + "\n\n" + u.text, pending.tokens + u.tokens, True, pending.sep, True, u.section)
            continue
        if pending is not None:
            u = Unit(pending.text + "\n\n" + u.text, pending.tokens + u.tokens, u.atomic, pending.sep, False, u.section, kind=u.kind)
            pending = None
        merged.append(u)
    if pending is not None:
        merged.append(pending)
    if not merged:
        return []
    vecs = HashingEmbedder().embed([m.text for m in merged])
    sims = [float(vecs[k] @ vecs[k + 1]) for k in range(len(merged) - 1)]
    thr = (statistics.mean(sims) - 0.5 * statistics.pstdev(sims)) if len(sims) > 1 else -1.0
    min_tokens = size // 4
    chunks, cur, cur_tok = [], [], 0
    for k, u in enumerate(merged):
        if cur:
            breakpoint_ = sims[k - 1] < thr and cur_tok >= min_tokens
            if not _fits(cur, u, cur_tok, size) or breakpoint_:
                chunks.append(_emit(cur, size))
                cur, cur_tok = [], 0
        cur.append(u)
        cur_tok += u.tokens
    if cur:
        chunks.append(_emit(cur, size))
    return chunks


# ------------------------------------------------------------------------------ public API
def chunk_document(doc: Document, strategy: str, size: int, overlap: int) -> list[RawChunk]:
    if strategy in ("fixed", "recursive"):
        validate_overlap(size, overlap)
    units = parse_units(doc.text, size)
    if strategy == "fixed":
        return pack(units, size, overlap)
    if strategy == "recursive":
        out: list[RawChunk] = []
        for group in _group_by_section(units):
            out.extend(pack(group, size, overlap))
        return out
    if strategy == "semantic":
        return _semantic(units, size)
    raise ValueError(f"unknown chunking strategy: {strategy}")


def chunk_documents(docs: list[Document], strategy: str, size: int, overlap: int) -> tuple[list[Chunk], dict]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    dupes = 0
    atomic_total = atomic_intact = 0
    boundaries: list[dict] = []
    for doc in docs:
        raws = chunk_document(doc, strategy, size, overlap)
        doc_chunks = []
        for r in raws:
            if not r.text:
                continue
            cid = chunk_id_for(doc.doc_id, r.text)
            if cid in seen:
                dupes += 1
                continue
            seen.add(cid)
            c = Chunk(cid, doc.doc_id, r.text, dict(doc.metadata), r.section, count_tokens(r.text), r.oversize)
            doc_chunks.append(c)
            chunks.append(c)
            if len(boundaries) < 40 and doc.doc_id == docs[0].doc_id:
                boundaries.append({
                    "chunk_id": cid[:12], "section": r.section, "tokens": c.token_count,
                    "overlap_tokens": r.overlap_tokens, "oversize": r.oversize,
                    "starts_with": r.text[:70].replace("\n", " "), "ends_with": r.text[-70:].replace("\n", " "),
                })
        # integrity check: every atomic block must live whole inside one chunk
        for r in raws:
            for block in r.atomic_blocks:
                atomic_total += 1
                if any(block in c.text for c in doc_chunks):
                    atomic_intact += 1
    sizes = [c.token_count for c in chunks]
    trace = {
        "strategy": strategy,
        "chunk_tokens": size,
        "chunk_overlap": overlap,
        "overlap_ratio": round(overlap / size, 3),
        "chunks": len(chunks),
        "duplicates_skipped": dupes,
        "avg_tokens": round(sum(sizes) / max(1, len(sizes)), 1),
        "max_tokens": max(sizes, default=0),
        "oversize_atomic_chunks": sum(1 for c in chunks if c.oversize),
        "atomic_blocks_total": atomic_total,
        "atomic_blocks_intact": atomic_intact,
        "sample_boundaries": boundaries,
    }
    return chunks, trace
