"""Dataset management — create, version, and label evaluation datasets from traces."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from agent_eval.models import Dataset
from agent_eval.storage.sqlite import SQLiteStorage


class DatasetManager:
    """Manages versioned datasets built from production trace samples."""

    def __init__(self, storage: SQLiteStorage):
        self.storage = storage

    def create_from_traces(
        self,
        name: str,
        trace_ids: list[str],
        labels: Optional[dict[str, dict[str, Any]]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Dataset:
        """Create a new dataset (version 1) from a set of trace IDs."""
        dataset = Dataset(
            name=name,
            version=1,
            trace_ids=trace_ids,
            labels=labels or {},
            metadata=metadata or {},
        )
        self.storage.save_dataset(dataset)
        return dataset

    def add_version(
        self,
        dataset_id: str,
        new_trace_ids: list[str],
        new_labels: Optional[dict[str, dict[str, Any]]] = None,
    ) -> Dataset:
        """Create a new version of an existing dataset."""
        existing = self.storage.get_dataset(dataset_id)
        if existing is None:
            raise KeyError(f"Dataset '{dataset_id}' not found")

        merged_ids = list(set(existing.trace_ids + new_trace_ids))
        merged_labels = {**existing.labels, **(new_labels or {})}

        new_dataset = Dataset(
            name=existing.name,
            version=existing.version + 1,
            trace_ids=merged_ids,
            labels=merged_labels,
            metadata={
                **existing.metadata,
                "previous_version": existing.version,
                "added_traces": len(new_trace_ids),
            },
        )
        self.storage.save_dataset(new_dataset)
        return new_dataset

    def add_labels(
        self,
        dataset_id: str,
        labels: dict[str, dict[str, Any]],
    ) -> Dataset:
        """Add or update labels for traces in a dataset."""
        dataset = self.storage.get_dataset(dataset_id)
        if dataset is None:
            raise KeyError(f"Dataset '{dataset_id}' not found")

        dataset.labels.update(labels)
        self.storage.save_dataset(dataset)
        return dataset

    def get_with_traces(self, dataset_id: str) -> Optional[tuple[Dataset, list[Any]]]:
        """Get a dataset with all its traces loaded."""
        dataset = self.storage.get_dataset(dataset_id)
        if dataset is None:
            return None
        traces = []
        for tid in dataset.trace_ids:
            trace = self.storage.get_trace(tid)
            if trace:
                traces.append(trace)
        return dataset, traces

    def list_all(self) -> list[Dataset]:
        return self.storage.list_datasets()

    def sample_traces_for_dataset(
        self, n: int = 20, agent_version: Optional[str] = None
    ) -> list[str]:
        """Sample N trace IDs from storage for dataset creation."""
        traces = self.storage.list_traces(agent_version=agent_version, limit=n * 2)
        import random
        sampled = random.sample(traces, min(n, len(traces)))
        return [t.id for t in sampled]
