"""Eval configuration for the research agent demo."""

from agent_eval.evals.registry import EvalRegistry
from agent_eval.evals.presets import builtin_evals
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
from agent_eval.models import EvalDef, EvalLayer, EvalType


def get_research_agent_evals() -> EvalRegistry:
    """Create a registry with evals tailored for the research agent."""
    registry = builtin_evals()

    # Override tool_call_completeness to expect actual tool function names
    registry.register(
        EvalDef(
            id="tool_call_completeness",
            name="Tool Call Completeness",
            description="Checks if expected tool types were called (search_tool, cite_tool)",
            layer=EvalLayer.DURING_TOOL,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
            metadata={"expected_tools": ["search_tool", "cite_tool"]},
        ),
        eval_tool_call_completeness,
    )

    # Override efficiency for research agent
    registry.register(
        EvalDef(
            id="efficiency",
            name="Efficiency",
            description="Measures steps and time for research tasks",
            layer=EvalLayer.END_TO_END,
            type=EvalType.DETERMINISTIC,
            threshold=0.5,
            metadata={"max_steps": 10, "max_duration_ms": 20000},
        ),
        eval_efficiency,
    )

    # Override reasoning_structure with keywords matching actual agent output
    registry.register(
        EvalDef(
            id="reasoning_structure",
            name="Reasoning Structure",
            description="Checks reasoning contains required structural elements",
            layer=EvalLayer.PRE_TOOL,
            type=EvalType.DETERMINISTIC,
            threshold=0.3,
            metadata={
                "required_elements": ["research", "identify", "search", "findings", "answer"],
            },
        ),
        eval_reasoning_structure,
    )

    # Override parameter_schema with correct tool names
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
                    "search_tool": {"required_params": ["query"]},
                    "summarize_tool": {"required_params": ["text"]},
                    "cite_tool": {"required_params": ["source"]},
                },
            },
        ),
        eval_parameter_schema,
    )

    return registry
