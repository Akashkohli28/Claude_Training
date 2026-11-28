"""LLM access through LangChain. Uses Claude when ANTHROPIC_API_KEY is set, otherwise returns None
so callers can use their deterministic offline fallbacks (keeps the demo/benchmark runnable)."""
from __future__ import annotations

import os
from functools import lru_cache

from .config import DEFAULT_MODEL


OPENROUTER_URL = "https://openrouter.ai/api/v1"
OPENROUTER_DEFAULT_MODEL = "anthropic/claude-haiku-5.5"   # cheap; override with RAG_MODEL


def provider() -> str | None:
    """'openrouter' (OPENROUTER_API_KEY) takes precedence over 'anthropic' (ANTHROPIC_API_KEY)."""
    if os.environ.get("RAG_OFFLINE") == "1":
        return None
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return None


def llm_available() -> bool:
    return provider() is not None


@lru_cache(maxsize=1)
def get_llm():
    prov = provider()
    if prov is None:
        return None
    if prov == "openrouter":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=os.environ.get("RAG_MODEL", OPENROUTER_DEFAULT_MODEL), base_url=OPENROUTER_URL,
                          api_key=os.environ["OPENROUTER_API_KEY"], max_tokens=4096, timeout=120, max_retries=2)
    from langchain_anthropic import ChatAnthropic
    # No temperature/top_p: removed on current Claude models (400). Effort kept low for latency.
    return ChatAnthropic(
        model=os.environ.get("RAG_MODEL", DEFAULT_MODEL),
        max_tokens=4096,
        timeout=120,
        max_retries=2,
    )


def invoke(system: str, user: str) -> str | None:
    llm = get_llm()
    if llm is None:
        return None
    from langchain_core.messages import HumanMessage, SystemMessage
    out = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    c = out.content
    if isinstance(c, list):
        c = "".join(b.get("text", "") for b in c if isinstance(b, dict) and b.get("type") == "text")
    return c
