"""Optional export to external platforms (LangSmith, Braintrust, etc.)."""

from __future__ import annotations

import json
from typing import Any, Optional

from agent_eval.models import Trace
from agent_eval.storage.sqlite import SQLiteStorage


def export_to_jsonl(
    storage: SQLiteStorage,
    output_path: str = "traces_export.jsonl",
    agent_version: Optional[str] = None,
    limit: int = 100,
) -> int:
    """Export traces as JSONL for import into LangSmith, Braintrust, etc."""
    traces = storage.list_traces(agent_version=agent_version, limit=limit)
    count = 0
    with open(output_path, "w") as f:
        for trace in traces:
            record = {
                "id": trace.id,
                "input": trace.task_input,
                "output": trace.final_output,
                "metadata": trace.metadata,
                "agent_version": trace.agent_version,
                "spans": [
                    {
                        "name": s.name,
                        "type": s.type.value,
                        "input": s.input,
                        "output": s.output,
                        "start_time": s.start_time.isoformat(),
                        "end_time": s.end_time.isoformat() if s.end_time else None,
                        "error": s.error,
                    }
                    for s in trace.spans
                ],
            }
            f.write(json.dumps(record) + "\n")
            count += 1
    return count


def export_dataset_csv(
    storage: SQLiteStorage,
    dataset_id: str,
    output_path: str = "dataset_export.csv",
) -> int:
    """Export a labeled dataset as CSV for external analysis."""
    import csv

    dataset = storage.get_dataset(dataset_id)
    if dataset is None:
        raise KeyError(f"Dataset '{dataset_id}' not found")

    count = 0
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["trace_id", "task", "final_output", "labels"])
        for tid in dataset.trace_ids:
            trace = storage.get_trace(tid)
            if trace:
                labels = json.dumps(dataset.labels.get(tid, {}))
                writer.writerow([
                    tid,
                    json.dumps(trace.task_input),
                    json.dumps(trace.final_output),
                    labels,
                ])
                count += 1
    return count
