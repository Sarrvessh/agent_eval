"""Built-in eval presets covering all three evaluation layers."""

from __future__ import annotations

from agent_eval.evals.deterministic import (
    eval_efficiency,
    eval_output_has_citations,
    eval_parameter_schema,
    eval_reasoning_structure,
    eval_tool_call_completeness,
)
from agent_eval.evals.model_based import (
    eval_goal_completion,
    eval_hallucination_check,
    eval_parameter_correctness,
    eval_reasoning_quality,
    eval_result_interpretation,
    eval_tool_selection,
)
from agent_eval.evals.registry import EvalRegistry
from agent_eval.models import EvalDef, EvalLayer, EvalType


def builtin_evals() -> EvalRegistry:
    """Create a registry with all built-in evals pre-registered."""

    registry = EvalRegistry()

    # ── Layer 1: Pre-tool-call ──────────────────────────────
    registry.register(
        EvalDef(
            id="reasoning_quality",
            name="Reasoning Quality",
            description="LLM judges whether agent reasoning is sound and relevant",
            layer=EvalLayer.PRE_TOOL,
            type=EvalType.MODEL_BASED,
            threshold=0.6,
        ),
        eval_reasoning_quality,
    )

    registry.register(
        EvalDef(
            id="reasoning_structure",
            name="Reasoning Structure",
            description="Checks reasoning contains required structural elements",
            layer=EvalLayer.PRE_TOOL,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
            metadata={
                "required_elements": ["analysis", "plan", "approach", "goal", "intent"],
            },
        ),
        eval_reasoning_structure,
    )

    registry.register(
        EvalDef(
            id="tool_selection",
            name="Tool Selection",
            description="LLM judges whether correct tools were selected",
            layer=EvalLayer.PRE_TOOL,
            type=EvalType.MODEL_BASED,
            threshold=0.6,
            metadata={
                "available_tools": ["search", "summarize", "cite"],
            },
        ),
        eval_tool_selection,
    )

    # ── Layer 2: At/after tool call ─────────────────────────
    registry.register(
        EvalDef(
            id="parameter_schema",
            name="Parameter Schema Validation",
            description="Validates tool call parameters against expected schema",
            layer=EvalLayer.DURING_TOOL,
            type=EvalType.DETERMINISTIC,
            threshold=0.7,
            metadata={
                "expected_schemas": {
                    "search": {"required_params": ["query"]},
                    "summarize": {"required_params": ["text"]},
                    "cite": {"required_params": ["source"]},
                },
            },
        ),
        eval_parameter_schema,
    )

    registry.register(
        EvalDef(
            id="parameter_correctness",
            name="Parameter Correctness",
            description="LLM judges if tool parameters are semantically correct",
            layer=EvalLayer.DURING_TOOL,
            type=EvalType.MODEL_BASED,
            threshold=0.6,
        ),
        eval_parameter_correctness,
    )

    registry.register(
        EvalDef(
            id="result_interpretation",
            name="Result Interpretation",
            description="LLM judges if agent correctly interpreted tool results",
            layer=EvalLayer.DURING_TOOL,
            type=EvalType.MODEL_BASED,
            threshold=0.6,
        ),
        eval_result_interpretation,
    )

    registry.register(
        EvalDef(
            id="tool_call_completeness",
            name="Tool Call Completeness",
            description="Checks if all expected tool types were called",
            layer=EvalLayer.DURING_TOOL,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
            metadata={
                "expected_tools": ["search"],
            },
        ),
        eval_tool_call_completeness,
    )

    # ── Layer 3: End-to-end ─────────────────────────────────
    registry.register(
        EvalDef(
            id="goal_completion",
            name="Goal Completion",
            description="LLM judges whether the agent accomplished the user's goal",
            layer=EvalLayer.END_TO_END,
            type=EvalType.MODEL_BASED,
            threshold=0.6,
        ),
        eval_goal_completion,
    )

    registry.register(
        EvalDef(
            id="efficiency",
            name="Efficiency",
            description="Measures steps taken and wall time vs thresholds",
            layer=EvalLayer.END_TO_END,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
            metadata={
                "max_steps": 8,
                "max_duration_ms": 30000,
            },
        ),
        eval_efficiency,
    )

    registry.register(
        EvalDef(
            id="hallucination_check",
            name="Hallucination Check",
            description="LLM checks final output for fabricated information",
            layer=EvalLayer.END_TO_END,
            type=EvalType.MODEL_BASED,
            threshold=0.7,
        ),
        eval_hallucination_check,
    )

    registry.register(
        EvalDef(
            id="output_citations",
            name="Output Citations",
            description="Verifies final output includes citations or sources",
            layer=EvalLayer.END_TO_END,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
        ),
        eval_output_has_citations,
    )

    return registry
