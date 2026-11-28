"""Structure-aware chunking: heading-based, tables/lists kept whole, recursive fallback."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Callable

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
TABLE_LINE = re.compile(r"^\s*\|")
LIST_LINE = re.compile(r"^\s*([-*]|\d+[.)])\s+")


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str            # text incl. breadcrumb (embedded + indexed)
    section: str
    meta: dict = field(default_factory=dict)


def parse_front_matter(md: str) -> tuple[dict, str]:
    if md.startswith("---"):
        end = md.find("\n---", 3)
        if end != -1:
            import yaml
            meta = yaml.safe_load(md[3:end]) or {}
            return meta, md[end + 4:].lstrip("\n")
    return {}, md


def split_blocks(body: str) -> list[tuple[str, str]]:
    """-> [(section_title, section_body)] split on headings (H2+ define sections)."""
    sections, title, buf = [], "Overview", []
    for line in body.splitlines():
        m = HEADING.match(line)
        if m and len(m.group(1)) >= 2:
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = m.group(2).strip(), []
        elif m:  # H1 = doc title, skip
            continue
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))
    return sections


def atomic_blocks(text: str) -> list[str]:
    """Paragraph-level blocks; a table or list is one atomic block."""
    blocks, cur, kind = [], [], None
    def flush():
        nonlocal cur, kind
        if cur:
            blocks.append("\n".join(cur)); cur, kind = [], None
    for line in text.splitlines():
        k = "table" if TABLE_LINE.match(line) else "list" if LIST_LINE.match(line) else \
            ("blank" if not line.strip() else "para")
        if k == "blank":
            flush(); continue
        if k in ("table", "list") and kind == k:
            cur.append(line)
        elif k in ("table", "list"):
            flush(); cur, kind = [line], k
        else:
            if kind in ("table", "list"):
                flush()
            cur.append(line); kind = "para"
    flush()
    return blocks


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def pack(blocks: list[str], size: int, overlap_pct: float, count: Callable[[str], int]) -> list[str]:
    """Greedy-pack blocks to <= size tokens; oversize paragraphs fall back to sentence splitting
    with overlap. Tables/lists are never split (may exceed size)."""
    units = []
    for b in blocks:
        if count(b) <= size or TABLE_LINE.match(b) or LIST_LINE.match(b):
            units.append(b)
        else:
            units.extend(_split_sentences(b))
    chunks, cur, cur_n = [], [], 0
    overlap_tokens = int(size * overlap_pct / 100)
    for u in units:
        n = count(u)
        if cur and cur_n + n > size:
            chunks.append("\n\n".join(cur))
            # overlap: carry trailing units totalling <= overlap_tokens
            carry, c = [], 0
            for prev in reversed(cur):
                pn = count(prev)
                if c + pn > overlap_tokens:
                    break
                carry.insert(0, prev); c += pn
            cur, cur_n = carry, c
        cur.append(u); cur_n += n
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_markdown(md: str, count: Callable[[str], int], cfg: dict, fallback_meta: dict | None = None) -> list[Chunk]:
    c = cfg["chunking"]
    meta, body = parse_front_matter(md)
    meta = {**(fallback_meta or {}), **meta}
    doc_id, title = meta["doc_id"], meta.get("title", meta["doc_id"])
    meta = {k: str(v) for k, v in meta.items()}
    raw: list[tuple[str, str]] = []  # (section, text)
    for section, text in split_blocks(body):
        for piece in pack(atomic_blocks(text), c["chunk_size_tokens"], c["chunk_overlap_pct"], count):
            raw.append((section, piece))
    # merge undersized chunks into the previous neighbour (or next if first)
    merged: list[list] = []
    for sec, txt in raw:
        if merged and count(txt) < c["min_chunk_tokens"] and count(merged[-1][1]) + count(txt) <= c["chunk_size_tokens"]:
            merged[-1][1] += "\n\n" + txt
            if sec not in merged[-1][0]:
                merged[-1][0] += " / " + sec
        else:
            merged.append([sec, txt])
    if len(merged) > 1 and count(merged[0][1]) < c["min_chunk_tokens"]:
        merged[1][1] = merged[0][1] + "\n\n" + merged[1][1]
        merged[1][0] = merged[0][0] + " / " + merged[1][0]
        merged.pop(0)
    out = []
    for i, (sec, txt) in enumerate(merged):
        out.append(Chunk(id=f"{doc_id}::{i}", doc_id=doc_id, section=sec,
                         text=f"{title} > {sec}\n{txt}", meta={**meta, "section": sec}))
    return out


def chunk_faq(data: dict) -> list[Chunk]:
    meta = {k: str(v) for k, v in data.items() if k != "items"}
    doc_id, title = data["doc_id"], data.get("title", data["doc_id"])
    out = []
    for i, it in enumerate(data["items"]):
        sec = it["q"]
        out.append(Chunk(id=f"{doc_id}::{i}", doc_id=doc_id, section=sec,
                         text=f"{title} > {sec}\nQ: {it['q']}\nA: {it['a']}",
                         meta={**meta, "section": sec}))
    return out
