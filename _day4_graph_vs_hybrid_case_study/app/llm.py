from __future__ import annotations
import threading
from .config import api_key, load_config

class LLMUnavailable(RuntimeError):
    pass

_cache: dict = {}
_lock = threading.Lock()

def get_llm(max_tokens: int | None = None, temperature: float | None = None):
    key = api_key()
    if not key:
        raise LLMUnavailable("OPENROUTER_API_KEY is not set (put it in ../.env). Retrieval still works.")
    f = load_config()["fixed"]
    mt, tp = max_tokens or f["max_tokens"], f["temperature"] if temperature is None else temperature
    with _lock:
        k = (mt, tp)
        if k not in _cache:
            from langchain_openai import ChatOpenAI
            _cache[k] = ChatOpenAI(model=f["llm_model"], api_key=key, base_url=f["base_url"],
                                   temperature=tp, max_tokens=mt, timeout=60, max_retries=1)
        return _cache[k]

def chat(system: str, user: str, max_tokens: int | None = None, temperature: float | None = None):
    """-> (text, usage dict)"""
    from langchain_core.messages import SystemMessage, HumanMessage
    msgs = ([SystemMessage(content=system)] if system else []) + [HumanMessage(content=user)]
    r = get_llm(max_tokens, temperature).invoke(msgs)
    um = getattr(r, "usage_metadata", None) or {}
    return (r.content if isinstance(r.content, str) else str(r.content)), {
        "prompt_tokens": um.get("input_tokens"), "completion_tokens": um.get("output_tokens")}
