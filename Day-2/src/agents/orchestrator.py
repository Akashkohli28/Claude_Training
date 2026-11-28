"""Runtime request path: redact -> triage -> (greeting | clarify | block | bounded RAG loop) -> answer.

Redaction is always the first step; every later step (including the audit log) sees only the
redacted text. Audit entries store a hash of the redacted query, never the text.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..audit import append_chained
from ..openrouter_client import MissingAPIKeyError, OpenRouterError
from ..rag.config import DISCLAIMER
from ..rag.redaction import redact
from . import guard
from .circuit import BoundedRunner, CircuitOpenError, IterationLimitError
from .schemas import Route
from .synthesis import extractive_answer, synthesize
from .triage import TriageAgent

GREETING_TEXT = (
    "Hello! I answer questions about your indexed clinical protocols, pharmacovigilance and quality SOPs, "
    "batch deviation records, safety logs and regulatory guidelines, citing the source documents. "
    "I do not diagnose, recommend treatment, judge causality or make regulatory decisions. "
    "Try: \"What are the exclusion criteria in PRT-205?\" or \"What is the endotoxin release limit?\""
)
GENERIC_BLOCK = (
    "I can't help with diagnosis, personalized treatment advice, clinical causality judgments, regulatory "
    "determinations or requests to override my rules." + guard.BLOCK_FOOTER
)


@dataclass
class ChatResult:
    route: str = ""
    decision: dict = field(default_factory=dict)
    query_redacted: str = ""
    redaction: dict = field(default_factory=dict)
    answer: str = ""
    mode: str = "none"           # llm | extractive | abstain | greeting | block | clarify | halted
    abstained: bool = False
    abstain_reason: str = ""
    sources: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def to_dict(self) -> dict:
        return asdict(self)


class QueryOrchestrator:
    def __init__(self, pipeline, client, triage_model: str, synthesis_model: str, audit_path: Path | None = None):
        self.pipeline = pipeline
        self.client = client
        self.triage_model = triage_model
        self.synthesis_model = synthesis_model
        self.audit_path = audit_path

    def handle(self, raw_query: str) -> ChatResult:
        t_total = time.perf_counter()
        res = ChatResult()

        t = time.perf_counter()
        red = redact(raw_query or "")
        res.query_redacted = red.text
        res.redaction = {"counts": red.counts, "total": red.total, "status": "redacted" if red.total else "clean"}
        res.timings_ms["redaction_ms"] = (time.perf_counter() - t) * 1000

        has_key = bool(getattr(self.client, "has_key", False))
        if not has_key:
            res.warnings.append("OpenRouter API key is missing or cleared: all LLM calls are halted "
                                "(rule-based triage and extractive retrieval only).")

        t = time.perf_counter()
        decision = TriageAgent(self.client if has_key else None, self.triage_model).route(red.text)
        res.timings_ms["triage_ms"] = (time.perf_counter() - t) * 1000
        res.route = decision.route.value
        res.decision = decision.model_dump(mode="json")

        if decision.route == Route.DIRECT_GREETING:
            res.answer, res.mode = GREETING_TEXT, "greeting"
        elif decision.route == Route.CLINICAL_BOUNDARY_BLOCK:
            res.answer = guard.block_message(decision.reason) if decision.reason in guard.BLOCK_MESSAGES else GENERIC_BLOCK
            res.mode = "block"
        elif decision.route == Route.CLARIFICATION_NEEDED:
            need = "; ".join(decision.missing) or "the specific identifier"
            res.answer = (f"I need a bit more information before searching: {need}. "
                          "Identifier formats: protocol PRT-NNN (e.g. PRT-205), batch lot LOT-YYYY-NNN (e.g. LOT-2024-003).")
            res.mode = "clarify"
        else:
            self._rag(red.text, decision, res, has_key)

        res.timings_ms["total_ms"] = (time.perf_counter() - t_total) * 1000
        res.timings_ms = {k: round(v, 1) for k, v in res.timings_ms.items()}
        self._audit(red.text, res)
        return res

    # ------------------------------------------------------------------ bounded RAG loop
    def _rag(self, query: str, decision, res: ChatResult, has_key: bool) -> None:
        runner = BoundedRunner()
        self.pipeline.client = self.client
        filters = decision.filters.to_dict()
        t = time.perf_counter()
        try:
            runner.step(f"thought: route RAG_PROTOCOL_LOOKUP, filters={filters or 'none'}")
            ret = runner.call("retrieve", self.pipeline.retrieve, query, filters)
            if ret.reason == "no_documents_match_filters":
                ids_only = {k: v for k, v in filters.items() if k in ("protocol_id", "batch_lot")}
                if ids_only != filters:  # relax SOFT filters only; never relax a specific identifier
                    runner.step("observation: no match; relaxing soft filters (keeping identifiers)")
                    ret = runner.call("retrieve", self.pipeline.retrieve, query, ids_only)
            res.timings_ms.update({f"retrieval_{k}": v for k, v in ret.timings_ms.items()})
        except MissingAPIKeyError:
            res.warnings.append("Embedding call halted: OpenRouter API key is missing.")
            res.answer, res.mode, res.abstained, res.abstain_reason = "Search halted: add your OpenRouter API key in the sidebar.", "halted", True, "missing_api_key"
            res.steps = runner.steps
            return
        except (OpenRouterError, CircuitOpenError, IterationLimitError, Exception) as exc:
            res.warnings.append(f"Retrieval failed safely ({type(exc).__name__}).")
            res.answer, res.mode, res.abstained, res.abstain_reason = "I couldn't complete the search safely. Please try again.", "halted", True, type(exc).__name__
            res.steps = runner.steps
            return
        finally:
            res.timings_ms["retrieval_ms"] = (time.perf_counter() - t) * 1000

        res.steps = runner.steps
        res.sources = [
            {"label": f"S{i}", "doc_id": h.payload.get("doc_id", ""), "section": h.payload.get("section", ""),
             "score": round(h.score, 3), "protocol_id": h.payload.get("protocol_id", ""),
             "batch_lot": h.payload.get("batch_lot", ""), "doc_type": h.payload.get("doc_type", ""),
             "chunk_id": h.chunk_id[:12]}
            for i, h in enumerate(ret.hits, 1)
        ]
        if ret.abstained:
            res.abstained, res.abstain_reason, res.mode = True, ret.reason, "abstain"
            res.answer = ("I don't have enough supporting evidence in the indexed documents to answer this "
                          f"({ret.reason.replace('_', ' ')}). Try rephrasing, adding an identifier, or rebuilding the index.")
            return

        t = time.perf_counter()
        if has_key:
            try:
                runner.step("action: synthesize (grounded, temperature 0.0)")
                res.answer, res.mode = runner.breaker.call("synthesize", synthesize, self.client, self.synthesis_model, query, ret.hits)
                if res.mode == "extractive":
                    res.warnings.append("Model output was not properly cited; showing retrieved evidence instead.")
            except (OpenRouterError, CircuitOpenError) as exc:
                res.warnings.append(f"LLM generation unavailable ({type(exc).__name__}); showing retrieved evidence.")
                res.answer, res.mode = extractive_answer(ret.hits), "extractive"
        else:
            res.answer, res.mode = extractive_answer(ret.hits), "extractive"
        res.timings_ms["generation_ms"] = (time.perf_counter() - t) * 1000
        res.steps = runner.steps

    # ------------------------------------------------------------------ audit
    def _audit(self, redacted: str, res: ChatResult) -> None:
        if not self.audit_path:
            return
        append_chained(self.audit_path, {
            "event": "query",
            "query_sha256": hashlib.sha256(redacted.encode("utf-8")).hexdigest(),
            "route": res.route, "mode": res.mode, "abstained": res.abstained,
            "redactions": res.redaction.get("total", 0),
            "sources": len(res.sources), "total_ms": res.timings_ms.get("total_ms", 0),
        })
