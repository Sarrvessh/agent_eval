"""Context-manager based instrumentation."""

from __future__ import annotations

from typing import Any, Optional

from agent_eval.models import Span, Trace
from agent_eval.tracing.span import (
    end_trace,
    end_span,
    start_span,
    start_trace,
)


class TraceContext:
    """Context manager that starts/ends a trace automatically."""

    def __init__(
        self,
        agent_version: str = "unknown",
        task_id: Optional[str] = None,
        **metadata: Any,
    ):
        self.agent_version = agent_version
        self.task_id = task_id
        self.metadata = metadata
        self.trace: Optional[Trace] = None

    def __enter__(self) -> Trace:
        self.trace = start_trace(
            agent_version=self.agent_version,
            task_id=self.task_id,
            **self.metadata,
        )
        return self.trace

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        if self.trace:
            end_trace(self.trace)
        return False
