"""Deployment gating — blocks releases when eval suites fail."""

from __future__ import annotations

from typing import Optional

from agent_eval.evals.registry import EvalRegistry
from agent_eval.models import EvalResult


class GateCheck:
    """Checks eval results against thresholds to gate deployments."""

    def __init__(
        self,
        registry: EvalRegistry,
        required_pass_rate: float = 0.8,
    ):
        self.registry = registry
        self.required_pass_rate = required_pass_rate

    def check(
        self,
        results: list[list[EvalResult]],
        critical_evals: Optional[list[str]] = None,
    ) -> tuple[bool, dict]:
        """
        Check if eval results pass the gate.
        Returns (passed, report).
        """
        critical_evals = critical_evals or []

        by_eval: dict[str, list[EvalResult]] = {}
        for trace_results in results:
            for r in trace_results:
                by_eval.setdefault(r.eval_id, []).append(r)

        report = {}
        all_passed = True

        for eval_id, rlist in by_eval.items():
            passed_count = sum(1 for r in rlist if r.passed)
            pass_rate = passed_count / len(rlist)
            is_critical = eval_id in critical_evals

            eval_passed = pass_rate >= self.required_pass_rate
            if is_critical and not eval_passed:
                all_passed = False

            report[eval_id] = {
                "pass_rate": pass_rate,
                "passed_count": passed_count,
                "total": len(rlist),
                "critical": is_critical,
                "gated": is_critical and not eval_passed,
            }

        # Overall check
        overall_pass_rate = sum(
            1 for rlist in by_eval.values()
            if sum(1 for r in rlist if r.passed) / len(rlist) >= self.required_pass_rate
        )
        overall_total = len(by_eval)
        overall_passed = (
            overall_pass_rate / overall_total >= self.required_pass_rate
            if overall_total > 0
            else True
        )

        if not all_passed or not overall_passed:
            all_passed = False

        report["_overall"] = {
            "passed": all_passed,
            "overall_pass_rate": overall_pass_rate / overall_total if overall_total > 0 else 1.0,
        }

        return all_passed, report

    def format_report(self, passed: bool, report: dict) -> str:
        """Format the gate report for display."""
        lines = [
            "=" * 50,
            f"DEPLOYMENT GATE: {'PASSED' if passed else 'BLOCKED'}",
            "=" * 50,
        ]

        overall = report.pop("_overall", {})
        for eval_id, data in report.items():
            status = "PASS" if not data.get("gated") else "FAIL (CRITICAL)"
            marker = "[CRITICAL]" if data.get("critical") else ""
            lines.append(
                f"  {eval_id} {marker}: {data['pass_rate']:.0%} "
                f"({data['passed_count']}/{data['total']}) — {status}"
            )

        lines.append(f"\n  Overall: {overall.get('overall_pass_rate', 0):.0%}")
        lines.append(f"  Required: {self.required_pass_rate:.0%}")
        lines.append("=" * 50)
        return "\n".join(lines)
