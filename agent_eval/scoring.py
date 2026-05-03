"""Score tracking and history — tracks agent performance across versions."""

from __future__ import annotations

from typing import Optional

from agent_eval.models import EvalResult, ScoreRecord
from agent_eval.storage.sqlite import SQLiteStorage


class ScoreTracker:
    """Computes and persists aggregate scores per agent version."""

    def __init__(self, storage: SQLiteStorage):
        self.storage = storage

    def record_scores(
        self, agent_version: str, results: list[list[EvalResult]]
    ) -> list[ScoreRecord]:
        """Compute aggregate scores from eval results and persist."""
        by_eval: dict[str, list[EvalResult]] = {}
        for trace_results in results:
            for r in trace_results:
                by_eval.setdefault(r.eval_id, []).append(r)

        records = []
        for eval_id, rlist in by_eval.items():
            scores = [r.score for r in rlist]
            passed = sum(1 for r in rlist if r.passed)
            record = ScoreRecord(
                agent_version=agent_version,
                eval_id=eval_id,
                avg_score=sum(scores) / len(scores),
                pass_rate=passed / len(rlist),
                num_traces=len(rlist),
            )
            self.storage.save_score_record(record)
            records.append(record)
        return records

    def get_history(
        self, agent_version: Optional[str] = None, eval_id: Optional[str] = None
    ) -> list[ScoreRecord]:
        return self.storage.get_score_history(agent_version, eval_id)

    def compare_versions(
        self, version_a: str, version_b: str
    ) -> dict[str, dict]:
        """Compare scores between two agent versions."""
        scores_a = {
            r.eval_id: r for r in self.storage.get_score_history(agent_version=version_a)
        }
        scores_b = {
            r.eval_id: r for r in self.storage.get_score_history(agent_version=version_b)
        }

        comparison = {}
        all_evals = set(scores_a.keys()) | set(scores_b.keys())
        for eval_id in all_evals:
            a = scores_a.get(eval_id)
            b = scores_b.get(eval_id)
            comparison[eval_id] = {
                "version_a": a.avg_score if a else None,
                "version_b": b.avg_score if b else None,
                "delta": (b.avg_score - a.avg_score) if (a and b) else None,
                "pass_rate_a": a.pass_rate if a else None,
                "pass_rate_b": b.pass_rate if b else None,
            }
        return comparison
