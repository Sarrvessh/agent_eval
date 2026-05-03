#!/usr/bin/env python3
"""End-to-end demo pipeline for the Agent Evaluation Framework.

This script:
1. Defines evals across 3 layers
2. Runs the research agent V1 on 10 tasks, capturing traces
3. Creates a labeled dataset from those traces
4. Runs the eval suite against the dataset
5. Computes and persists score history
6. Runs agent V2 on the same tasks
7. Compares V1 vs V2 scores
8. Demonstrates deployment gating
9. Exports results for dashboard viewing
"""

import json
import os
import sys

# Ensure the project root is on the path
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

# Also add the examples directory itself
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_eval.storage.sqlite import SQLiteStorage
from agent_eval.datasets import DatasetManager
from agent_eval.runner import EvalRunner
from agent_eval.scoring import ScoreTracker
from agent_eval.gating import GateCheck
from agent_eval.export import export_to_jsonl

from evals_config import get_research_agent_evals
from research_agent.agent import run_research_agent
from research_agent.prompts import RESEARCH_TASKS


def main():
    print("=" * 60)
    print("  AGENT EVALUATION FRAMEWORK — DEMO PIPELINE")
    print("=" * 60)

    # ── Setup ───────────────────────────────────────────────
    db_path = os.path.join(os.path.dirname(__file__), "..", "demo_data.db")
    storage = SQLiteStorage(db_path)
    registry = get_research_agent_evals()
    runner = EvalRunner(registry, storage)
    tracker = ScoreTracker(storage)
    ds_manager = DatasetManager(storage)

    print(f"\nStorage: {os.path.abspath(db_path)}")
    print(f"Registered evals: {len(registry.list_defs())}")
    for e in registry.list_defs():
        print(f"  [{e.layer.value}] {e.name} ({e.type.value})")

    # ── PHASE 1: Run agent V1, capture traces ──────────────
    print("\n" + "-" * 40)
    print("PHASE 1: Running agent V1 on research tasks...")
    print("-" * 40)

    for i, task in enumerate(RESEARCH_TASKS):
        question = task["question"]
        print(f"  [{i+1}/{len(RESEARCH_TASKS)}] {question[:70]}...")
        result, trace = run_research_agent(question, agent_version="v1", storage=storage)

    print(f"\n  Traces captured: {storage.trace_count()}")

    # ── PHASE 2: Create labeled dataset ─────────────────────
    print("\n" + "-" * 40)
    print("PHASE 2: Creating labeled evaluation dataset...")
    print("-" * 40)

    traces = storage.list_traces(agent_version="v1", limit=20)
    trace_ids = [t.id for t in traces]
    print(f"  Available traces: {len(trace_ids)}")

    # Simulate human labeling
    labels = {}
    for i, t in enumerate(traces):
        quality = 0.7 + (0.3 * ((i % 3) / 2))  # 0.7–0.85 range
        labels[t.id] = {
            "overall_quality": round(quality, 2),
            "labeler": "simulated_human",
            "notes": f"Task {i+1} evaluation",
        }

    dataset = ds_manager.create_from_traces(
        name="research_agent_v1_dataset",
        trace_ids=trace_ids,
        labels=labels,
        metadata={"description": "V1 agent research task traces"},
    )
    print(f"  Dataset created: {dataset.name} (v{dataset.version})")
    print(f"  Traces: {len(dataset.trace_ids)}")
    print(f"  Labels: {len(dataset.labels)}")

    # ── PHASE 3: Run eval suite ─────────────────────────────
    print("\n" + "-" * 40)
    print("PHASE 3: Running evaluation suite on V1 traces...")
    print("-" * 40)

    all_results = []
    for t in traces:
        results = runner.run_on_trace(t)
        all_results.append(results)

    summary = runner.summary(all_results)
    for eval_id, data in sorted(summary.items()):
        status = "PASS" if data["pass_rate"] >= 0.7 else "FAIL"
        print(f"  {eval_id}: {data['avg_score']:.2f} ({data['pass_rate']:.0%}) — {status}")

    # ── PHASE 4: Record score history ───────────────────────
    print("\n" + "-" * 40)
    print("PHASE 4: Recording score history for V1...")
    print("-" * 40)

    records = tracker.record_scores("v1", all_results)
    for r in records:
        print(f"  {r.eval_id}: avg={r.avg_score:.2f}, pass_rate={r.pass_rate:.0%}")

    # ── PHASE 5: Run agent V2, compare ─────────────────────
    print("\n" + "-" * 40)
    print("PHASE 5: Running agent V2 and comparing...")
    print("-" * 40)

    for i, task in enumerate(RESEARCH_TASKS):
        question = task["question"]
        print(f"  [{i+1}/{len(RESEARCH_TASKS)}] {question[:70]}...")
        result, trace = run_research_agent(question, agent_version="v2", storage=storage)

    v2_traces = storage.list_traces(agent_version="v2", limit=20)
    print(f"  V2 traces captured: {len(v2_traces)}")

    v2_all_results = []
    for t in v2_traces:
        results = runner.run_on_trace(t)
        v2_all_results.append(results)

    v2_summary = runner.summary(v2_all_results)
    tracker.record_scores("v2", v2_all_results)

    # Comparison
    comparison = tracker.compare_versions("v1", "v2")
    print("\n  V1 vs V2 Comparison:")
    for eval_id, data in sorted(comparison.items()):
        delta = data["delta"]
        if delta is not None:
            arrow = "↑" if delta > 0 else "↓" if delta < 0 else "→"
            print(
                f"    {eval_id}: v1={data['version_a']:.2f} → v2={data['version_b']:.2f} "
                f"({arrow} {abs(delta):.2f})"
            )

    # ── PHASE 6: Deployment gating demonstration ───────────
    print("\n" + "-" * 40)
    print("PHASE 6: Deployment gating check...")
    print("-" * 40)

    gate = GateCheck(registry, required_pass_rate=0.6)
    passed, gate_report = gate.check(
        v2_all_results,
        critical_evals=["goal_completion", "hallucination_check", "tool_selection"],
    )
    print(gate.format_report(passed, gate_report))

    # ── PHASE 7: Export ─────────────────────────────────────
    print("\n" + "-" * 40)
    print("PHASE 7: Exporting...")
    print("-" * 40)

    export_path = os.path.join(os.path.dirname(__file__), "..", "traces_export.jsonl")
    count = export_to_jsonl(storage, export_path)
    print(f"  Exported {count} traces to {export_path}")

    # ── Summary ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DEMO COMPLETE")
    print("=" * 60)
    print(f"\n  Database: {os.path.abspath(db_path)}")
    print(f"  Total traces: {storage.trace_count()}")
    print(f"  Agent versions: {storage.get_all_agent_versions()}")
    print(f"  Export: {export_path}")
    print(f"\n  To view the dashboard, run:")
    print(f"    streamlit run dashboards/streamlit_app.py")
    print()


if __name__ == "__main__":
    main()
