"""Agent Evaluation Framework — multi-layer evals for AI agents."""

from agent_eval.models import (
    Span,
    SpanType,
    Trace,
    EvalDef,
    EvalType,
    EvalLayer,
    EvalResult,
    Dataset,
    ScoreRecord,
)
from agent_eval.tracing.span import get_current_span, get_current_trace
from agent_eval.tracing.decorators import trace, tool
from agent_eval.tracing.context import TraceContext
from agent_eval.evals.registry import EvalRegistry
from agent_eval.evals.presets import builtin_evals
from agent_eval.runner import EvalRunner
from agent_eval.storage.sqlite import SQLiteStorage
from agent_eval.datasets import DatasetManager
from agent_eval.scoring import ScoreTracker
from agent_eval.gating import GateCheck

__all__ = [
    "Span",
    "SpanType",
    "Trace",
    "EvalDef",
    "EvalType",
    "EvalLayer",
    "EvalResult",
    "Dataset",
    "ScoreRecord",
    "get_current_span",
    "get_current_trace",
    "trace",
    "tool",
    "TraceContext",
    "EvalRegistry",
    "builtin_evals",
    "EvalRunner",
    "SQLiteStorage",
    "DatasetManager",
    "ScoreTracker",
    "GateCheck",
]
