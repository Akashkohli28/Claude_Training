"""Plain data containers shared by the RAG stages."""
from __future__ import annotations

from dataclasses import dataclass, field

META_KEYS = ("protocol_id", "therapeutic_area", "batch_lot", "effective_date", "doc_type")


@dataclass
class Document:
    doc_id: str
    doc_type: str            # protocol | sop | batch_log | safety_log
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    metadata: dict = field(default_factory=dict)
    section: str = ""
    token_count: int = 0
    oversize: bool = False
    subword_ids: list = field(default_factory=list)
    lex_tokens: list = field(default_factory=list)

    def payload(self) -> dict:
        """Flat, JSON/Chroma/Qdrant-safe payload (no None values)."""
        p = {k: str(self.metadata.get(k, "") or "") for k in META_KEYS}
        p.update(
            doc_id=self.doc_id,
            section=self.section,
            text=self.text,
            token_count=int(self.token_count),
            oversize=bool(self.oversize),
        )
        return p

    @classmethod
    def from_payload(cls, chunk_id: str, p: dict) -> "Chunk":
        return cls(
            chunk_id=chunk_id,
            doc_id=p.get("doc_id", ""),
            text=p.get("text", ""),
            metadata={k: p.get(k, "") for k in META_KEYS},
            section=p.get("section", ""),
            token_count=int(p.get("token_count", 0)),
            oversize=bool(p.get("oversize", False)),
        )
