"""Core Pydantic models for the Agent Evaluation Framework."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class SpanType(str, Enum):
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FINAL_OUTPUT = "final_output"


class EvalLayer(str, Enum):
    PRE_TOOL = "pre_tool"
    DURING_TOOL = "during_tool"
    END_TO_END = "end_to_end"


class EvalType(str, Enum):
    DETERMINISTIC = "deterministic"
    MODEL_BASED = "model_based"


class Span(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    parent_id: Optional[str] = None
    name: str
    type: SpanType
    start_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    end_time: Optional[datetime] = None
    input: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return 0
        return (self.end_time - self.start_time).total_seconds() * 1000


class Trace(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_version: str = "unknown"
    task_id: Optional[str] = None
    task_input: dict[str, Any] = Field(default_factory=dict)
    final_output: dict[str, Any] = Field(default_factory=dict)
    spans: list[Span] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def root_span(self) -> Optional[Span]:
        for s in self.spans:
            if s.parent_id is None:
                return s
        return self.spans[0] if self.spans else None

    @property
    def total_duration_ms(self) -> float:
        if not self.spans:
            return 0
        starts = min(s.start_time for s in self.spans)
        ends = max((s.end_time or s.start_time) for s in self.spans)
        return (ends - starts).total_seconds() * 1000

    def spans_by_type(self, span_type: SpanType) -> list[Span]:
        return [s for s in self.spans if s.type == span_type]


class EvalDef(BaseModel):
    id: str
    name: str
    description: str = ""
    layer: EvalLayer
    type: EvalType
    threshold: float = 0.7
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    eval_id: str
    trace_id: str
    score: float
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Dataset(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    version: int = 1
    trace_ids: list[str] = Field(default_factory=list)
    labels: dict[str, dict[str, Any]] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoreRecord(BaseModel):
    agent_version: str
    eval_id: str
    avg_score: float
    pass_rate: float
    num_traces: int
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
