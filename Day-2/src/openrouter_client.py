"""OpenRouter client: key handled in memory only, explicit timeout, exponential backoff on 429.

Never logs or stores prompts, responses or the API key. Telemetry keeps metadata only
(model, status, latency, token counts, cost).
"""
from __future__ import annotations

import time
from typing import Callable

import requests

from .rag.config import OPENROUTER_BASE_URL, OPENROUTER_MAX_RETRIES, OPENROUTER_TIMEOUT_S


class OpenRouterError(Exception):
    pass


class MissingAPIKeyError(OpenRouterError):
    pass


class AuthError(OpenRouterError):
    pass


class RateLimitError(OpenRouterError):
    pass


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None,
        timeout: float = OPENROUTER_TIMEOUT_S,
        max_retries: int = OPENROUTER_MAX_RETRIES,
        base_url: str = OPENROUTER_BASE_URL,
        session=None,
        sleep: Callable[[float], None] = time.sleep,
        telemetry: list | None = None,
    ):
        self._api_key = (api_key or "").strip()
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_url = base_url.rstrip("/")
        self._session = session or requests
        self._sleep = sleep
        self.telemetry = telemetry if telemetry is not None else []
        self.backoff_log: list[float] = []

    # ------------------------------------------------------------------ plumbing
    @property
    def has_key(self) -> bool:
        return bool(self._api_key)

    def _require_key(self) -> None:
        if not self._api_key:
            raise MissingAPIKeyError("OpenRouter API key is missing. Enter it in the sidebar.")

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        self._require_key()  # halts BEFORE any network call
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        url = f"{self.base_url}{path}"
        attempt = 0
        while True:
            try:
                resp = self._session.request(method, url, headers=headers, json=payload, timeout=self.timeout)
            except requests.Timeout as exc:
                raise OpenRouterError(f"OpenRouter request timed out after {self.timeout}s") from None
            except requests.RequestException as exc:
                raise OpenRouterError(f"OpenRouter unreachable ({type(exc).__name__})") from None
            status = resp.status_code
            if status == 429:
                if attempt >= self.max_retries:
                    raise RateLimitError(f"OpenRouter rate limit (HTTP 429) persisted after {self.max_retries} retries")
                delay = float(2 ** attempt)  # 1s, 2s, 4s, 8s ...
                self.backoff_log.append(delay)
                self._sleep(delay)
                attempt += 1
                continue
            if status in (401, 403):
                raise AuthError(f"OpenRouter rejected the API key (HTTP {status})")
            if status >= 400:
                raise OpenRouterError(f"OpenRouter returned HTTP {status}")
            try:
                return resp.json()
            except ValueError:
                raise OpenRouterError("OpenRouter returned a non-JSON response") from None

    def _record(self, kind: str, model: str, started: float, usage: dict | None, status: str) -> None:
        usage = usage or {}
        self.telemetry.append(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "kind": kind,
                "model": model,
                "status": status,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "total_tokens": usage.get("total_tokens", 0),
                "cost_usd": usage.get("cost", 0.0) or 0.0,
            }
        )

    # ------------------------------------------------------------------ API calls
    def chat(self, model: str, messages: list[dict], temperature: float = 0.0, max_tokens: int = 700) -> str:
        started = time.perf_counter()
        try:
            data = self._request(
                "POST", "/chat/completions",
                {"model": model, "messages": messages, "temperature": temperature,
                 "max_tokens": max_tokens, "usage": {"include": True}},
            )
        except OpenRouterError as exc:
            self._record("chat", model, started, None, type(exc).__name__)
            raise
        self._record("chat", model, started, data.get("usage"), "ok")
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise OpenRouterError("OpenRouter response had no message content") from None

    def embeddings(self, model: str, inputs: list[str]) -> list[list[float]]:
        started = time.perf_counter()
        try:
            data = self._request("POST", "/embeddings", {"model": model, "input": inputs})
        except OpenRouterError as exc:
            self._record("embedding", model, started, None, type(exc).__name__)
            raise
        self._record("embedding", model, started, data.get("usage"), "ok")
        try:
            return [row["embedding"] for row in sorted(data["data"], key=lambda r: r.get("index", 0))]
        except (KeyError, TypeError):
            raise OpenRouterError("OpenRouter response had no embeddings") from None

    def test_connection(self) -> str:
        """Returns: connected | no_key | invalid_key | rate_limited | unreachable | error."""
        if not self._api_key:
            return "no_key"
        try:
            self._request("GET", "/auth/key")
            return "connected"
        except AuthError:
            return "invalid_key"
        except RateLimitError:
            return "rate_limited"
        except OpenRouterError as exc:
            return "unreachable" if "unreachable" in str(exc) or "timed out" in str(exc) else "error"
