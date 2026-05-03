"""Decorator-based instrumentation: @trace and @tool."""

from __future__ import annotations

import functools
from typing import Any, Callable

from agent_eval.models import SpanType
from agent_eval.tracing.span import end_span, start_span


def trace(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    span_type: SpanType = SpanType.REASONING,
):
    """Decorate a function to auto-create a span around its execution."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            span_name = name or fn.__name__
            span = start_span(
                name=span_name,
                span_type=span_type,
                input_data={"args": str(args)[:500], "kwargs": str(kwargs)[:500]},
            )
            try:
                result = fn(*args, **kwargs)
                end_span(span, output={"result": str(result)[:1000]})
                return result
            except Exception as exc:
                end_span(span, error=str(exc))
                raise

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
):
    """Decorate a tool function — creates TOOL_CALL and TOOL_RESULT spans."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            tool_name = name or fn.__name__
            params = kwargs if kwargs else (
                dict(zip(fn.__code__.co_varnames[: len(args)], args)) if hasattr(fn, "__code__") else {}
            )
            call_span = start_span(
                name=f"tool_call:{tool_name}",
                span_type=SpanType.TOOL_CALL,
                input_data={"tool": tool_name, "params": {k: str(v)[:200] for k, v in params.items()}},
            )
            try:
                result = fn(*args, **kwargs)
                end_span(call_span)
                start_span(
                    name=f"tool_result:{tool_name}",
                    span_type=SpanType.TOOL_RESULT,
                    input_data={"tool": tool_name, "result": str(result)[:1000]},
                )
                end_span()
                return result
            except Exception as exc:
                end_span(call_span, error=str(exc))
                raise

        return wrapper

    if func is not None:
        return decorator(func)
    return decorator
