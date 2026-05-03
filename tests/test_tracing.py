"""Tests for tracing layer."""

import pytest

from agent_eval.models import SpanType, Trace
from agent_eval.tracing.span import (
    end_trace,
    end_span,
    get_current_span,
    get_current_trace,
    start_span,
    start_trace,
    span_context,
)
from agent_eval.tracing.decorators import tool, trace
from agent_eval.tracing.context import TraceContext


class TestSpanLifecycle:
    def test_start_and_end_trace(self):
        trace = start_trace(agent_version="test")
        assert trace.agent_version == "test"
        assert len(trace.spans) == 0
        ended = end_trace(trace)
        assert ended is trace

    def test_start_span_within_trace(self):
        trace = start_trace()
        span = start_span("test_op", SpanType.REASONING)
        assert span.trace_id == trace.id
        assert span in trace.spans
        end_span(span)
        assert span.end_time is not None
        end_trace(trace)

    def test_start_span_without_trace_raises(self):
        with pytest.raises(RuntimeError, match="Cannot create span outside"):
            start_span("bad", SpanType.REASONING)

    def test_span_context_manager(self):
        trace = start_trace()
        with span_context("ctx_test", SpanType.TOOL_CALL):
            assert get_current_span() is not None
        assert get_current_span() is None
        end_trace(trace)

    def test_span_context_exception(self):
        trace = start_trace()
        with pytest.raises(ValueError):
            with span_context("error_test", SpanType.TOOL_CALL):
                raise ValueError("test error")
        span = trace.spans[0]
        assert span.error == "test error"
        end_trace(trace)

    def test_span_parent_child(self):
        trace = start_trace()
        parent = start_span("parent", SpanType.REASONING)
        child = start_span("child", SpanType.TOOL_CALL)
        assert child.parent_id == parent.id
        end_span(child)
        assert get_current_span() is parent
        end_span(parent)
        end_trace(trace)

    def test_trace_spans_by_type(self):
        trace = start_trace()
        s1 = start_span("r1", SpanType.REASONING)
        end_span(s1)
        s2 = start_span("t1", SpanType.TOOL_CALL)
        end_span(s2)
        s3 = start_span("t2", SpanType.TOOL_CALL)
        end_span(s3)
        end_trace(trace)

        reasoning = trace.spans_by_type(SpanType.REASONING)
        tool_calls = trace.spans_by_type(SpanType.TOOL_CALL)
        assert len(reasoning) == 1
        assert len(tool_calls) == 2


class TestDecorators:
    def test_trace_decorator(self):
        trace_obj = start_trace()

        @trace
        def my_fn(x: int) -> str:
            return f"result_{x}"

        result = my_fn(42)
        assert result == "result_42"
        assert len(trace_obj.spans) >= 1
        end_trace(trace_obj)

    def test_tool_decorator(self):
        trace_obj = start_trace()

        @tool
        def my_tool(param: str) -> str:
            return f"processed_{param}"

        result = my_tool("hello")
        assert result == "processed_hello"
        tool_spans = trace_obj.spans_by_type(SpanType.TOOL_CALL)
        result_spans = trace_obj.spans_by_type(SpanType.TOOL_RESULT)
        assert len(tool_spans) >= 1
        assert len(result_spans) >= 1
        end_trace(trace_obj)


class TestTraceContext:
    def test_context_manager(self):
        with TraceContext(agent_version="ctx_test") as trace:
            assert trace.agent_version == "ctx_test"
            assert get_current_trace() is trace

        assert get_current_trace() is None

    def test_nested_context(self):
        with TraceContext(agent_version="outer") as t1:
            # inner context replaces outer — the outer trace is ended
            with TraceContext(agent_version="inner") as t2:
                assert t2.agent_version == "inner"
