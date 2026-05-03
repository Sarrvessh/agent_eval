"""Eval registry — central place to register and discover evals."""

from __future__ import annotations

from typing import Any, Callable, Optional

from agent_eval.models import EvalDef, EvalResult, Trace


class EvalRegistry:
    """Registry of evaluation functions, keyed by eval definition ID."""

    def __init__(self):
        self._evals: dict[str, EvalDef] = {}
        self._functions: dict[str, Callable[[Trace, EvalDef], EvalResult]] = {}

    def register(
        self,
        eval_def: EvalDef,
        fn: Callable[[Trace, EvalDef], EvalResult],
    ) -> None:
        """Register an eval definition and its implementation."""
        self._evals[eval_def.id] = eval_def
        self._functions[eval_def.id] = fn

    def get_def(self, eval_id: str) -> Optional[EvalDef]:
        return self._evals.get(eval_id)

    def get_fn(self, eval_id: str) -> Optional[Callable[[Trace, EvalDef], EvalResult]]:
        return self._functions.get(eval_id)

    def list_defs(self) -> list[EvalDef]:
        return list(self._evals.values())

    def list_by_layer(self, layer: str) -> list[EvalDef]:
        return [e for e in self._evals.values() if e.layer.value == layer]

    def run_eval(self, eval_id: str, trace: Trace) -> EvalResult:
        """Run a single eval against a trace."""
        eval_def = self._evals.get(eval_id)
        fn = self._functions.get(eval_id)
        if eval_def is None or fn is None:
            raise KeyError(f"Eval '{eval_id}' not registered")
        return fn(trace, eval_def)

    def run_all(self, trace: Trace) -> list[EvalResult]:
        """Run all registered evals against a trace."""
        return [self.run_eval(eid, trace) for eid in self._evals]
