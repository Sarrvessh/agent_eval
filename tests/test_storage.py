"""Tests for storage, datasets, runner, scoring, and gating."""

import os
import tempfile

import pytest

from agent_eval.models import (
    Dataset,
    EvalDef,
    EvalLayer,
    EvalResult,
    EvalType,
    Span,
    SpanType,
    Trace,
)
from agent_eval.storage.sqlite import SQLiteStorage
from agent_eval.datasets import DatasetManager
from agent_eval.runner import EvalRunner
from agent_eval.scoring import ScoreTracker
from agent_eval.gating import GateCheck
from agent_eval.evals.registry import EvalRegistry


@pytest.fixture
def storage():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    s = SQLiteStorage(path)
    yield s
    s.close()
    os.unlink(path)


@pytest.fixture
def sample_trace():
    trace = Trace(id="t1", agent_version="v1", task_input={"question": "test"})
    trace.spans = [
        Span(trace_id="t1", name="reason", type=SpanType.REASONING, input={"text": "planning"}),
        Span(trace_id="t1", name="tool_call:search", type=SpanType.TOOL_CALL, input={"tool": "search", "params": {"query": "test"}}),
        Span(trace_id="t1", name="tool_result:search", type=SpanType.TOOL_RESULT, input={"result": "found stuff"}),
    ]
    return trace


class TestSQLiteStorage:
    def test_save_and_get_trace(self, storage, sample_trace):
        storage.save_trace(sample_trace)
        loaded = storage.get_trace("t1")
        assert loaded is not None
        assert loaded.agent_version == "v1"
        assert len(loaded.spans) == 3

    def test_list_traces(self, storage, sample_trace):
        storage.save_trace(sample_trace)
        t2 = Trace(id="t2", agent_version="v2")
        storage.save_trace(t2)
        assert storage.trace_count() == 2

        v1_traces = storage.list_traces(agent_version="v1")
        assert len(v1_traces) == 1

    def test_save_and_get_eval_def(self, storage):
        edef = EvalDef(id="e1", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC)
        storage.save_eval_def(edef)
        loaded = storage.get_eval_def("e1")
        assert loaded is not None
        assert loaded.name == "Test"

    def test_eval_results(self, storage, sample_trace):
        storage.save_eval_def(EvalDef(id="e1", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC))
        storage.save_trace(sample_trace)
        result = EvalResult(eval_id="e1", trace_id="t1", score=0.85, passed=True)
        storage.save_eval_result(result)

        results = storage.get_results_for_trace("t1")
        assert len(results) == 1
        assert results[0].score == 0.85

    def test_datasets(self, storage):
        ds = Dataset(id="d1", name="My Dataset", trace_ids=["t1", "t2"], labels={"t1": {"quality": 0.9}})
        storage.save_dataset(ds)
        loaded = storage.get_dataset("d1")
        assert loaded is not None
        assert loaded.name == "My Dataset"
        assert len(loaded.trace_ids) == 2

    def test_score_history(self, storage):
        from agent_eval.models import ScoreRecord
        sr = ScoreRecord(agent_version="v1", eval_id="e1", avg_score=0.8, pass_rate=0.9, num_traces=10)
        storage.save_score_record(sr)
        history = storage.get_score_history(agent_version="v1")
        assert len(history) == 1


class TestDatasetManager:
    def test_create_and_version(self, storage, sample_trace):
        storage.save_trace(sample_trace)
        dm = DatasetManager(storage)

        ds = dm.create_from_traces("test_ds", ["t1"], labels={"t1": {"quality": 0.9}})
        assert ds.version == 1
        assert len(ds.trace_ids) == 1

        ds2 = dm.add_version(ds.id, ["t1"], {"t1": {"quality": 0.95}})
        assert ds2.version == 2


class TestEvalRunner:
    def test_run_and_summarize(self, storage, sample_trace):
        storage.save_trace(sample_trace)

        registry = EvalRegistry()
        edef = EvalDef(id="e1", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC)

        def test_fn(trace, edef):
            return EvalResult(eval_id=edef.id, trace_id=trace.id, score=0.7, passed=True)

        registry.register(edef, test_fn)

        runner = EvalRunner(registry, storage)
        results = runner.run_on_trace(sample_trace)
        assert len(results) == 1

        summary = runner.summary([results])
        assert "e1" in summary
        assert summary["e1"]["avg_score"] == 0.7


class TestGateCheck:
    def test_pass(self):
        registry = EvalRegistry()
        edef = EvalDef(id="e1", name="Test", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC)

        def test_fn(trace, edef):
            return EvalResult(eval_id=edef.id, trace_id=trace.id, score=0.9, passed=True)

        registry.register(edef, test_fn)

        results = [[EvalResult(eval_id="e1", trace_id="t1", score=0.9, passed=True)]]
        gate = GateCheck(registry, required_pass_rate=0.7)
        passed, report = gate.check(results)
        assert passed

    def test_fail_critical(self):
        registry = EvalRegistry()
        edef = EvalDef(id="e1", name="Critical", layer=EvalLayer.END_TO_END, type=EvalType.DETERMINISTIC)

        def test_fn(trace, edef):
            return EvalResult(eval_id=edef.id, trace_id=trace.id, score=0.3, passed=False)

        registry.register(edef, test_fn)

        results = [[EvalResult(eval_id="e1", trace_id="t1", score=0.3, passed=False)]]
        gate = GateCheck(registry, required_pass_rate=0.7)
        passed, report = gate.check(results, critical_evals=["e1"])
        assert not passed
