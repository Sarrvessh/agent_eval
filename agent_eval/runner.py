"""Eval runner — executes eval suites against traces."""

from __future__ import annotations

from typing import Optional

from agent_eval.evals.registry import EvalRegistry
from agent_eval.models import EvalResult, Trace
from agent_eval.storage.sqlite import SQLiteStorage


class EvalRunner:
    """Runs registered evals against traces and persists results."""

    def __init__(
        self,
        registry: EvalRegistry,
        storage: Optional[SQLiteStorage] = None,
    ):
        self.registry = registry
        self.storage = storage

        if storage:
            for eval_def in registry.list_defs():
                storage.save_eval_def(eval_def)

    def run_on_trace(self, trace: Trace) -> list[EvalResult]:
        """Run all registered evals on a single trace."""
        results = self.registry.run_all(trace)
        if self.storage:
            self.storage.save_eval_results(results)
        return results

    def run_on_traces(self, traces: list[Trace]) -> list[list[EvalResult]]:
        """Run all registered evals on multiple traces."""
        return [self.run_on_trace(t) for t in traces]

    def run_from_dataset(
        self, dataset_id: str
    ) -> list[list[EvalResult]]:
        """Run all evals on all traces in a dataset."""
        if self.storage is None:
            raise RuntimeError("Storage required to load dataset traces")

        dataset = self.storage.get_dataset(dataset_id)
        if dataset is None:
            raise KeyError(f"Dataset '{dataset_id}' not found")

        all_results = []
        for tid in dataset.trace_ids:
            trace = self.storage.get_trace(tid)
            if trace:
                all_results.append(self.run_on_trace(trace))
        return all_results

    def summary(self, results: list[list[EvalResult]]) -> dict[str, dict]:
        """Produce a summary of eval results grouped by eval ID."""
        by_eval: dict[str, list[EvalResult]] = {}
        for trace_results in results:
            for r in trace_results:
                by_eval.setdefault(r.eval_id, []).append(r)

        summary = {}
        for eval_id, rlist in by_eval.items():
            scores = [r.score for r in rlist]
            passed = sum(1 for r in rlist if r.passed)
            summary[eval_id] = {
                "avg_score": sum(scores) / len(scores),
                "pass_rate": passed / len(rlist),
                "total": len(rlist),
                "passed": passed,
                "failed": len(rlist) - passed,
            }
        return summary
