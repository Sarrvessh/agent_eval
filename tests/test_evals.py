"""Tests for evals layer."""

import pytest

from agent_eval.models import EvalDef, EvalLayer, EvalType, Span, SpanType, Trace
from agent_eval.evals.deterministic import (
    eval_efficiency,
    eval_output_has_citations,
    eval_parameter_schema,
    eval_reasoning_structure,
    eval_tool_call_completeness,
)
from agent_eval.evals.registry import EvalRegistry


def _make_span(name, stype, input_data=None, output=None):
    return Span(
        trace_id="t1",
        name=name,
        type=stype,
        input=input_data or {},
        output=output or {},
    )


class TestDeterministicEvals:
    def test_parameter_schema_valid(self):
        trace = Trace(id="t1", agent_version="v1")
        trace.spans = [
            _make_span("call", SpanType.TOOL_CALL, {"tool": "search", "params": {"query": "rust"}}),
        ]
        edef = EvalDef(
            id="ps", name="Test", layer=EvalLayer.DURING_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"expected_schemas": {"search": {"required_params": ["query"]}}},
        )
        result = eval_parameter_schema(trace, edef)
        assert result.score == 1.0
        assert result.passed

    def test_parameter_schema_missing(self):
        trace = Trace(id="t1", agent_version="v1")
        trace.spans = [
            _make_span("call", SpanType.TOOL_CALL, {"tool": "search", "params": {}}),
        ]
        edef = EvalDef(
            id="ps", name="Test", layer=EvalLayer.DURING_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"expected_schemas": {"search": {"required_params": ["query"]}}},
        )
        result = eval_parameter_schema(trace, edef)
        assert result.score == 0.0
        assert not result.passed

    def test_parameter_schema_no_tool_calls(self):
        trace = Trace(id="t1", agent_version="v1")
        edef = EvalDef(
            id="ps", name="Test", layer=EvalLayer.DURING_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"expected_schemas": {}},
        )
        result = eval_parameter_schema(trace, edef)
        assert result.score == 1.0

    def test_tool_call_completeness_all_called(self):
        trace = Trace(id="t1", agent_version="v1")
        trace.spans = [
            _make_span("s", SpanType.TOOL_CALL, {"tool": "search"}),
            _make_span("c", SpanType.TOOL_CALL, {"tool": "cite"}),
        ]
        edef = EvalDef(
            id="tc", name="Test", layer=EvalLayer.DURING_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"expected_tools": ["search", "cite"]},
        )
        result = eval_tool_call_completeness(trace, edef)
        assert result.score == 1.0

    def test_tool_call_completeness_missing(self):
        trace = Trace(id="t1", agent_version="v1")
        trace.spans = [
            _make_span("s", SpanType.TOOL_CALL, {"tool": "search"}),
        ]
        edef = EvalDef(
            id="tc", name="Test", layer=EvalLayer.DURING_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"expected_tools": ["search", "cite"]},
        )
        result = eval_tool_call_completeness(trace, edef)
        assert result.score == 0.5

    def test_efficiency(self):
        trace = Trace(id="t1", agent_version="v1")
        for i in range(3):
            trace.spans.append(_make_span(f"t{i}", SpanType.TOOL_CALL))
        edef = EvalDef(
            id="eff", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC,
            metadata={"max_steps": 10, "max_duration_ms": 20000},
        )
        result = eval_efficiency(trace, edef)
        assert result.score > 0.5

    def test_output_has_citations_true(self):
        trace = Trace(id="t1", final_output={"answer": "Result [Source: example.com]"})
        result = eval_output_has_citations(trace, EvalDef(
            id="oc", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC,
        ))
        assert result.passed

    def test_output_has_citations_false(self):
        trace = Trace(id="t1", final_output={"answer": "Just some text"})
        result = eval_output_has_citations(trace, EvalDef(
            id="oc", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC,
        ))
        assert not result.passed

    def test_reasoning_structure(self):
        trace = Trace(id="t1", agent_version="v1")
        trace.spans = [
            _make_span("r", SpanType.REASONING, output={"result": "Analysis: need to plan approach for goal identification"}),
        ]
        edef = EvalDef(
            id="rs", name="Test", layer=EvalLayer.PRE_TOOL, type=EvalType.DETERMINISTIC,
            metadata={"required_elements": ["analysis", "plan", "goal"]},
        )
        result = eval_reasoning_structure(trace, edef)
        assert result.score > 0.5


class TestEvalRegistry:
    def test_register_and_run(self):
        registry = EvalRegistry()

        edef = EvalDef(
            id="test_eval", name="Test", layer=EvalLayer.END_TO_END,
            type=EvalType.DETERMINISTIC,
        )

        def test_fn(trace, edef):
            from agent_eval.models import EvalResult
            return EvalResult(eval_id=edef.id, trace_id=trace.id, score=0.8, passed=True)

        registry.register(edef, test_fn)
        assert len(registry.list_defs()) == 1

        trace = Trace(id="t1")
        result = registry.run_eval("test_eval", trace)
        assert result.score == 0.8
        assert result.passed

    def test_run_all(self):
        registry = EvalRegistry()

        for i in range(3):
            edef = EvalDef(
                id=f"eval_{i}", name=f"Eval {i}",
                layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC,
            )

            def make_fn(idx):
                def fn(trace, edef):
                    from agent_eval.models import EvalResult
                    return EvalResult(eval_id=edef.id, trace_id=trace.id, score=0.5 + idx * 0.1, passed=True)
                return fn

            registry.register(edef, make_fn(i))

        trace = Trace(id="t1")
        results = registry.run_all(trace)
        assert len(results) == 3
