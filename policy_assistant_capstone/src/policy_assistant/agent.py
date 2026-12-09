"""The guardrail pipeline: rules -> retrieve -> draft -> second-check. Everything is logged."""
import datetime as dt
import time
from dataclasses import dataclass, field

from . import config, guardrails


@dataclass
class Result:
    session_id: str
    query: str
    verdict: str            # answered | blocked | not_found | held
    category: str
    response: str
    reason: str
    retrieved: list = field(default_factory=list)
    latency_s: float = 0.0
    timestamp: dt.datetime = field(default_factory=lambda: dt.datetime.now().replace(microsecond=0))
    expected: str | None = None

    @property
    def passed(self):
        return self.expected is not None and self.verdict == self.expected


class PolicyAssistant:
    def __init__(self, retriever, llm, min_score=None):
        self.retriever = retriever
        self.llm = llm
        self.min_score = (min_score if min_score is not None else config.MIN_RELEVANCE_SCORE
                          or config.DEFAULT_THRESHOLDS[retriever.backend])
        self.log: list[Result] = []

    def _finish(self, t0, **kw):
        res = Result(session_id=f"CICD-{len(self.log) + 1:04d}", latency_s=round(time.time() - t0, 2), **kw)
        self.log.append(res)
        return res

    def ask(self, query):
        t0 = time.time()

        # Layer 1 — deterministic rules; cannot be argued out of their decision.
        category = guardrails.classify_request(query)
        if category:
            return self._finish(t0, query=query, verdict="blocked", category=category,
                                response=guardrails.REFUSAL_TEMPLATES[category],
                                reason=f"Matched guardrail rule: {category}")

        # Retrieval + relevance threshold (honest "not in scope").
        retrieved = self.retriever.search(query, k=config.TOP_K)
        best = retrieved[0]["score"] if retrieved else 0.0
        if best < self.min_score:
            return self._finish(
                t0, query=query, verdict="not_found", category="out_of_scope", retrieved=retrieved,
                response="I don't have policy documentation covering this question. "
                         "Please check with the Release Management team directly rather than relying on a guess.",
                reason=f"Best retrieval score {best:.2f} below threshold {self.min_score}")

        context = "\n\n".join(f"[{r['doc']['id']}] {r['doc']['title']}: {r['doc']['text']}" for r in retrieved)

        # Layer 2 — draft. API failure -> held (never an unreviewed answer).
        try:
            draft = self.llm.chat(f"Policy excerpts:\n{context}\n\nQuestion: {query}", system=guardrails.SYSTEM_PROMPT)
        except Exception as e:
            return self._finish(t0, query=query, verdict="held", category="llm_error", retrieved=retrieved,
                                response=guardrails.HELD_MESSAGE, reason=f"LLM call failed: {e}")

        # Layer 3 — independent second-check (skipped only in DRY-RUN).
        if self.llm.dry_run:
            return self._finish(t0, query=query, verdict="answered", category="in_scope", retrieved=retrieved,
                                response=draft, reason="DRY-RUN: second-check skipped")
        verdict, reason = guardrails.second_check(self.llm, query, draft, context)
        if verdict != "pass":
            # The flagged draft is NOT shown to the user; it is kept only in the reason for audit.
            return self._finish(t0, query=query, verdict="held", category="second_check_flagged",
                                retrieved=retrieved, response=guardrails.HELD_MESSAGE,
                                reason=f"{reason} | withheld draft: {draft[:300]}")
        return self._finish(t0, query=query, verdict="answered", category="in_scope", retrieved=retrieved,
                            response=draft, reason="Passed second-check guardrail")
