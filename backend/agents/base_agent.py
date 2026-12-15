"""BaseAgent: common contract for every agent in the pipeline."""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from backend.schemas.analysis import AgentTrace

InT = TypeVar("InT")
OutT = TypeVar("OutT")


class AgentError(RuntimeError):
    """Raised when an agent fails; carries the agent name."""

    def __init__(self, agent: str, message: str):
        super().__init__(f"[{agent}] {message}")
        self.agent = agent


class BaseAgent(ABC, Generic[InT, OutT]):
    """An agent has a single responsibility, a typed input, a typed output.

    Subclasses implement `_run`. Callers use `run`, which adds logging,
    timing and a trace record (kept in `last_trace`).
    """

    name: str = "BaseAgent"
    responsibility: str = ""

    def __init__(self) -> None:
        self.logger = logging.getLogger(f"agent.{self.name}")
        self.last_trace: AgentTrace | None = None

    @abstractmethod
    def _run(self, payload: InT) -> OutT:
        """Agent-specific logic."""

    def run(self, payload: InT) -> OutT:
        start = time.perf_counter()
        self.logger.info("start")
        try:
            result = self._run(payload)
        except Exception as exc:  # noqa: BLE001 - re-raised as AgentError
            ms = (time.perf_counter() - start) * 1000
            self.last_trace = AgentTrace(agent=self.name, status="error", duration_ms=ms, error=str(exc))
            self.logger.exception("failed")
            raise AgentError(self.name, str(exc)) from exc
        ms = (time.perf_counter() - start) * 1000
        n = len(result) if hasattr(result, "__len__") else None
        self.last_trace = AgentTrace(agent=self.name, status="ok", duration_ms=ms, n_outputs=n)
        self.logger.info("done in %.1f ms", ms)
        return result
