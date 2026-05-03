"""Span and trace context management using contextvars."""

from __future__ import annotations

import contextvars
from typing import Optional

from agent_eval.models import Span, Trace

_current_span: contextvars.ContextVar[Optional[Span]] = contextvars.ContextVar(
    "current_span", default=None
)
_current_trace: contextvars.ContextVar[Optional[Trace]] = contextvars.ContextVar(
    "current_trace", default=None
)


def get_current_span() -> Optional[Span]:
    return _current_span.get()


def get_current_trace() -> Optional[Trace]:
    return _current_trace.get()


def set_current_span(span: Span) -> None:
    _current_span.set(span)


def set_current_trace(trace: Trace) -> None:
    _current_trace.set(trace)


def reset_context() -> None:
    _current_span.set(None)
    _current_trace.set(None)
