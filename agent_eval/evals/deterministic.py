"""Deterministic evals — schema validation, parameter checks, structural rules."""

from __future__ import annotations

import json
from typing import Any

from agent_eval.models import EvalDef, EvalResult, SpanType, Trace


def eval_parameter_schema(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """Check that tool call parameters match expected schema."""
    tool_calls = trace.spans_by_type(SpanType.TOOL_CALL)
    if not tool_calls:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=1.0, passed=True,
            details={"reason": "No tool calls to validate"},
        )

    expected_schemas = eval_def.metadata.get("expected_schemas", {})
    if not expected_schemas:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=1.0, passed=True,
            details={"reason": "No expected schemas defined"},
        )

    total_checks = 0
    passed_checks = 0
    details_parts = []

    for span in tool_calls:
        tool_name = span.input.get("tool", "")
        expected = expected_schemas.get(tool_name, {}).get("required_params", [])
        if not expected:
            continue
        params = span.input.get("params", {})
        for param in expected:
            total_checks += 1
            if param in params and params[param]:
                passed_checks += 1
            else:
                details_parts.append(f"Missing required param '{param}' in {tool_name}")

    score = passed_checks / total_checks if total_checks > 0 else 1.0
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id, score=score,
        passed=score >= eval_def.threshold,
        details={
            "passed_checks": passed_checks,
            "total_checks": total_checks,
            "failures": details_parts,
        },
    )


def eval_tool_call_completeness(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """Check that all expected tool types were called."""
    expected_tools = set(eval_def.metadata.get("expected_tools", []))
    if not expected_tools:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=1.0, passed=True,
            details={"reason": "No expected tools defined"},
        )

    called_tools = set()
    for span in trace.spans_by_type(SpanType.TOOL_CALL):
        tool_name = span.input.get("tool", "")
        called_tools.add(tool_name)

    missing = expected_tools - called_tools
    extra = called_tools - expected_tools
    score = len(expected_tools - missing) / len(expected_tools) if expected_tools else 1.0

    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id, score=score,
        passed=score >= eval_def.threshold,
        details={
            "expected": list(expected_tools),
            "called": list(called_tools),
            "missing": list(missing),
            "extra": list(extra),
        },
    )


def eval_efficiency(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """Evaluate agent efficiency — steps, time, tool calls."""
    max_steps = eval_def.metadata.get("max_steps", 10)
    max_duration_ms = eval_def.metadata.get("max_duration_ms", 60000)

    tool_calls = trace.spans_by_type(SpanType.TOOL_CALL)
    num_steps = len(tool_calls)
    duration = trace.total_duration_ms

    step_score = max(0.0, 1.0 - (num_steps / max_steps)) if max_steps > 0 else 1.0
    time_score = max(0.0, 1.0 - (duration / max_duration_ms)) if max_duration_ms > 0 else 1.0
    score = (step_score + time_score) / 2

    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id, score=score,
        passed=score >= eval_def.threshold,
        details={
            "num_steps": num_steps,
            "max_steps": max_steps,
            "step_score": step_score,
            "duration_ms": duration,
            "max_duration_ms": max_duration_ms,
            "time_score": time_score,
        },
    )


def eval_reasoning_structure(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """Check that reasoning spans contain expected structural elements."""
    reasoning_spans = trace.spans_by_type(SpanType.REASONING)
    required_elements = eval_def.metadata.get("required_elements", [])

    if not reasoning_spans:
        return EvalResult(
            eval_id=eval_def.id, trace_id=trace.id, score=0.0, passed=False,
            details={"reason": "No reasoning spans found"},
        )

    element_scores = []
    for span in reasoning_spans:
        output_text = str(span.output.get("result", ""))
        found = sum(1 for el in required_elements if el.lower() in output_text.lower())
        score = found / len(required_elements) if required_elements else 1.0
        element_scores.append(score)

    avg_score = sum(element_scores) / len(element_scores)

    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id, score=avg_score,
        passed=avg_score >= eval_def.threshold,
        details={
            "reasoning_spans": len(reasoning_spans),
            "required_elements": required_elements,
            "per_span_scores": element_scores,
        },
    )


def eval_output_has_citations(trace: Trace, eval_def: EvalDef) -> EvalResult:
    """Check that final output contains citations/sources."""
    final = trace.final_output.get("answer", trace.final_output.get("result", ""))
    if isinstance(final, dict):
        final = json.dumps(final)
    final_str = str(final)

    has_citations = any(
        marker in final_str.lower()
        for marker in ["source:", "citation:", "reference:", "[", "http"]
    )

    score = 1.0 if has_citations else 0.0
    return EvalResult(
        eval_id=eval_def.id, trace_id=trace.id, score=score,
        passed=has_citations,
        details={"has_citations": has_citations},
    )
