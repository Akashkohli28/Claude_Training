"""Circuit breaker + bounded ReAct-style tool runner."""
from __future__ import annotations

from ..rag.config import CIRCUIT_BREAKER_LIMIT, MAX_ITERATIONS


class CircuitOpenError(Exception):
    pass


class IterationLimitError(Exception):
    pass


class CircuitBreaker:
    """Trips a tool after `limit` identical failures; once open the tool is never called again."""

    def __init__(self, limit: int = CIRCUIT_BREAKER_LIMIT):
        self.limit = limit
        self.failures: dict[tuple[str, str], int] = {}
        self.open: set[str] = set()

    def call(self, tool: str, fn, *args, **kwargs):
        if tool in self.open:
            raise CircuitOpenError(f"circuit breaker open for tool '{tool}'")
        try:
            result = fn(*args, **kwargs)
        except CircuitOpenError:
            raise
        except Exception as exc:
            sig = (tool, f"{type(exc).__name__}:{str(exc)[:80]}")
            self.failures[sig] = self.failures.get(sig, 0) + 1
            if self.failures[sig] >= self.limit:
                self.open.add(tool)
            raise
        return result


class BoundedRunner:
    """Counts iterations against MAX_ITERATIONS and routes tool calls through the breaker."""

    def __init__(self, max_iterations: int = MAX_ITERATIONS, breaker: CircuitBreaker | None = None):
        self.max_iterations = max_iterations
        self.breaker = breaker or CircuitBreaker()
        self.iterations = 0
        self.steps: list[str] = []

    def step(self, note: str) -> None:
        if self.iterations >= self.max_iterations:
            raise IterationLimitError(f"ReAct loop exceeded max_iterations={self.max_iterations}")
        self.iterations += 1
        self.steps.append(f"{self.iterations}. {note}")

    def call(self, tool: str, fn, *args, **kwargs):
        self.step(f"action: {tool}")
        return self.breaker.call(tool, fn, *args, **kwargs)
