"""Middleware / interceptor pattern for agent run loops."""

from __future__ import annotations

from typing import Any, Callable, Optional, Protocol

from agent_eval.models import Span, SpanType, Trace
from agent_eval.tracing.span import end_span, end_trace, start_span, start_trace


class AgentStep(Protocol):
    """Protocol for a single step in an agent run loop."""

    input: dict[str, Any]
    output: dict[str, Any]
    step_type: str
    metadata: dict[str, Any]


class MiddlewareHook(Protocol):
    """A hook that runs before/after each agent step."""

    def on_step_start(self, step: AgentStep, trace: Trace) -> None: ...
    def on_step_end(self, step: AgentStep, trace: Trace) -> None: ...
    def on_trace_start(self, trace: Trace) -> None: ...
    def on_trace_end(self, trace: Trace) -> None: ...


class TracingMiddleware:
    """Built-in middleware that creates spans for each agent step."""

    def __init__(self, agent_version: str = "unknown"):
        self.agent_version = agent_version
        self._active_spans: dict[str, Span] = {}

    def on_trace_start(self, trace: Trace) -> None:
        pass

    def on_trace_end(self, trace: Trace) -> None:
        pass

    def on_step_start(self, step: AgentStep, trace: Trace) -> None:
        span_type = SpanType.REASONING
        if step.step_type in ("tool_call", "action"):
            span_type = SpanType.TOOL_CALL
        elif step.step_type == "observation":
            span_type = SpanType.TOOL_RESULT
        elif step.step_type == "final":
            span_type = SpanType.FINAL_OUTPUT

        span = start_span(
            name=f"step:{step.step_type}",
            span_type=span_type,
            input_data=step.input,
            **step.metadata,
        )
        self._active_spans[step.step_type] = span

    def on_step_end(self, step: AgentStep, trace: Trace) -> None:
        span = self._active_spans.pop(step.step_type, None)
        if span:
            end_span(span, output=step.output)


class AgentRunner:
    """Wraps an agent run loop with middleware hooks."""

    def __init__(
        self,
        agent_fn: Callable[[dict[str, Any]], dict[str, Any]],
        agent_version: str = "unknown",
        middlewares: Optional[list[MiddlewareHook]] = None,
    ):
        self.agent_fn = agent_fn
        self.agent_version = agent_version
        self.middlewares = middlewares or [TracingMiddleware(agent_version)]

    def run(self, task_input: dict[str, Any], task_id: Optional[str] = None) -> tuple[dict[str, Any], Trace]:
        """Execute the agent with middleware hooks."""
        trace = start_trace(
            agent_version=self.agent_version,
            task_id=task_id,
            task_input=task_input,
        )

        for mw in self.middlewares:
            mw.on_trace_start(trace)

        try:
            result = self.agent_fn(task_input)
            trace.final_output = result or {}
        except Exception as exc:
            trace.metadata["error"] = str(exc)
            result = {"error": str(exc)}
        finally:
            for mw in self.middlewares:
                mw.on_trace_end(trace)
            end_trace(trace)

        return result, trace
