"""Base eval protocol and result types."""

from __future__ import annotations

from typing import Any, Callable, Protocol

from agent_eval.models import EvalDef, EvalResult, Trace


class EvalFn(Protocol):
    """Protocol for an evaluation function."""

    def __call__(
        self, trace: Trace, eval_def: EvalDef, **kwargs: Any
    ) -> EvalResult: ...


EvalFunction = Callable[[Trace, EvalDef], EvalResult]
