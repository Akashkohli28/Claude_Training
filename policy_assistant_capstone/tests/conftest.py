import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policy_assistant import PolicyAssistant  # noqa: E402
from policy_assistant.retrieval import Retriever, load_knowledge_base  # noqa: E402


class FakeLLM:
    """Scriptable stand-in for the OpenRouter client (no network)."""
    dry_run = False
    model = "fake"

    def __init__(self, draft="Per [CM-004], Friday deployments after 15:00 are frozen.",
                 review='{"verdict": "pass", "reason": "ok"}', fail_draft=False):
        self.draft, self.review, self.fail_draft = draft, review, fail_draft
        self.calls = 0

    def chat(self, prompt, system, **kw):
        self.calls += 1
        if "compliance reviewer" in system:
            return self.review
        if self.fail_draft:
            raise RuntimeError("boom")
        return self.draft


@pytest.fixture(scope="session")
def retriever():
    return Retriever(load_knowledge_base(), backend="tfidf")


@pytest.fixture
def make_assistant(retriever):
    def _make(llm=None, min_score=0.1):
        return PolicyAssistant(retriever, llm or FakeLLM(), min_score=min_score)
    return _make
