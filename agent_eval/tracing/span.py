"""Span lifecycle management."""

from __future__ import annotations

import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Generator, Optional

from agent_eval.models import Span, SpanType, Trace
from agent_eval.tracing import (
    _current_span,
    _current_trace,
    get_current_span,
    get_current_trace,
    reset_context,
    set_current_span,
    set_current_trace,
)


def start_trace(
    agent_version: str = "unknown",
    task_id: Optional[str] = None,
    **metadata: Any,
) -> Trace:
    """Start a new trace and set it as current."""
    trace = Trace(agent_version=agent_version, task_id=task_id, metadata=metadata)
    set_current_trace(trace)
    return trace


def end_trace(trace: Optional[Trace] = None, final_output: Optional[dict] = None) -> Trace:
    """Finalise the current trace."""
    t = trace or get_current_trace()
    if t is None:
        raise RuntimeError("No active trace to end")
    if final_output:
        t.final_output = final_output
    reset_context()
    return t


def start_span(
    name: str,
    span_type: SpanType,
    input_data: Optional[dict[str, Any]] = None,
    parent: Optional[Span] = None,
    **metadata: Any,
) -> Span:
    """Create a new span within the current trace."""
    trace = get_current_trace()
    if trace is None:
        raise RuntimeError("Cannot create span outside of an active trace")

    parent_span = parent or get_current_span()
    span = Span(
        trace_id=trace.id,
        parent_id=parent_span.id if parent_span else None,
        name=name,
        type=span_type,
        input=input_data or {},
        metadata=metadata,
    )
    trace.spans.append(span)
    set_current_span(span)
    return span


def end_span(
    span: Optional[Span] = None,
    output: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Span:
    """Finalise a span and pop back to its parent."""
    s = span or get_current_span()
    if s is None:
        raise RuntimeError("No active span to end")
    s.end_time = datetime.now(timezone.utc)
    if output:
        s.output = output
    if error:
        s.error = error

    trace = get_current_trace()
    parent_span: Optional[Span] = None
    if trace and s.parent_id:
        for candidate in trace.spans:
            if candidate.id == s.parent_id:
                parent_span = candidate
                break
    set_current_span(parent_span)
    return s


@contextmanager
def span_context(
    name: str,
    span_type: SpanType,
    input_data: Optional[dict[str, Any]] = None,
    **metadata: Any,
) -> Generator[Span, None, None]:
    """Context manager that auto-closes the span on exit."""
    span = start_span(name, span_type, input_data, **metadata)
    try:
        yield span
    except Exception as exc:
        end_span(span, error=str(exc))
        raise
    else:
        if not span.end_time:
            end_span(span)
