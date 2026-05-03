"""SQLite storage backend for traces, eval results and score history."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Optional

from agent_eval.models import Dataset, EvalDef, EvalResult, ScoreRecord, Span, SpanType, Trace


class SQLiteStorage:
    """SQLite-backed persistent storage for agent evaluation data."""

    def __init__(self, db_path: str = "agent_eval.db"):
        self.db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    def _init_db(self) -> None:
        c = self.conn
        c.executescript("""
            CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY,
                agent_version TEXT NOT NULL,
                task_id TEXT,
                task_input TEXT NOT NULL DEFAULT '{}',
                final_output TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS spans (
                id TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL REFERENCES traces(id),
                parent_id TEXT,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT,
                input TEXT NOT NULL DEFAULT '{}',
                output TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                error TEXT
            );

            CREATE TABLE IF NOT EXISTS eval_defs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                layer TEXT NOT NULL,
                type TEXT NOT NULL,
                threshold REAL NOT NULL DEFAULT 0.7,
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS eval_results (
                eval_id TEXT NOT NULL,
                trace_id TEXT NOT NULL,
                score REAL NOT NULL,
                passed INTEGER NOT NULL,
                details TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL,
                PRIMARY KEY (eval_id, trace_id),
                FOREIGN KEY (eval_id) REFERENCES eval_defs(id),
                FOREIGN KEY (trace_id) REFERENCES traces(id)
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                trace_ids TEXT NOT NULL DEFAULT '[]',
                labels TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS score_history (
                agent_version TEXT NOT NULL,
                eval_id TEXT NOT NULL,
                avg_score REAL NOT NULL,
                pass_rate REAL NOT NULL,
                num_traces INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                PRIMARY KEY (agent_version, eval_id, timestamp)
            );

            CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
            CREATE INDEX IF NOT EXISTS idx_spans_type ON spans(type);
            CREATE INDEX IF NOT EXISTS idx_results_trace ON eval_results(trace_id);
            CREATE INDEX IF NOT EXISTS idx_results_eval ON eval_results(eval_id);
            CREATE INDEX IF NOT EXISTS idx_scores_version ON score_history(agent_version);
        """)
        self.conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Traces ──────────────────────────────────────────────

    def save_trace(self, trace: Trace) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO traces(id, agent_version, task_id, task_input, final_output, metadata, created_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                trace.id, trace.agent_version, trace.task_id,
                json.dumps(trace.task_input), json.dumps(trace.final_output),
                json.dumps(trace.metadata), trace.created_at.isoformat(),
            ),
        )
        for span in trace.spans:
            self.conn.execute(
                "INSERT OR REPLACE INTO spans(id, trace_id, parent_id, name, type, start_time, end_time, input, output, metadata, error) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    span.id, span.trace_id, span.parent_id, span.name,
                    span.type.value, span.start_time.isoformat(),
                    span.end_time.isoformat() if span.end_time else None,
                    json.dumps(span.input), json.dumps(span.output),
                    json.dumps(span.metadata), span.error,
                ),
            )
        self.conn.commit()

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        row = self.conn.execute("SELECT * FROM traces WHERE id=?", (trace_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_trace(row)

    def list_traces(
        self, agent_version: Optional[str] = None, limit: int = 100, offset: int = 0
    ) -> list[Trace]:
        if agent_version:
            rows = self.conn.execute(
                "SELECT * FROM traces WHERE agent_version=? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (agent_version, limit, offset),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM traces ORDER BY created_at DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [self._row_to_trace(r) for r in rows]

    def trace_count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]

    def _row_to_trace(self, row: sqlite3.Row) -> Trace:
        span_rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id=? ORDER BY start_time", (row["id"],)
        ).fetchall()
        spans = [
            Span(
                id=sr["id"], trace_id=sr["trace_id"], parent_id=sr["parent_id"],
                name=sr["name"], type=SpanType(sr["type"]),
                start_time=datetime.fromisoformat(sr["start_time"]),
                end_time=datetime.fromisoformat(sr["end_time"]) if sr["end_time"] else None,
                input=json.loads(sr["input"]), output=json.loads(sr["output"]),
                metadata=json.loads(sr["metadata"]), error=sr["error"],
            )
            for sr in span_rows
        ]
        return Trace(
            id=row["id"], agent_version=row["agent_version"], task_id=row["task_id"],
            task_input=json.loads(row["task_input"]),
            final_output=json.loads(row["final_output"]),
            metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            spans=spans,
        )

    # ── Eval Defs ───────────────────────────────────────────

    def save_eval_def(self, eval_def: EvalDef) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO eval_defs(id, name, description, layer, type, threshold, metadata) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                eval_def.id, eval_def.name, eval_def.description,
                eval_def.layer.value, eval_def.type.value, eval_def.threshold,
                json.dumps(eval_def.metadata),
            ),
        )
        self.conn.commit()

    def get_eval_def(self, eval_id: str) -> Optional[EvalDef]:
        row = self.conn.execute("SELECT * FROM eval_defs WHERE id=?", (eval_id,)).fetchone()
        if row is None:
            return None
        return EvalDef(
            id=row["id"], name=row["name"], description=row["description"],
            layer=row["layer"], type=row["type"], threshold=row["threshold"],
            metadata=json.loads(row["metadata"]),
        )

    def list_eval_defs(self) -> list[EvalDef]:
        rows = self.conn.execute("SELECT * FROM eval_defs").fetchall()
        return [
            EvalDef(
                id=r["id"], name=r["name"], description=r["description"],
                layer=r["layer"], type=r["type"], threshold=r["threshold"],
                metadata=json.loads(r["metadata"]),
            )
            for r in rows
        ]

    # ── Eval Results ────────────────────────────────────────

    def save_eval_result(self, result: EvalResult) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO eval_results(eval_id, trace_id, score, passed, details, timestamp) "
            "VALUES(?,?,?,?,?,?)",
            (
                result.eval_id, result.trace_id, result.score,
                1 if result.passed else 0, json.dumps(result.details),
                result.timestamp.isoformat(),
            ),
        )
        self.conn.commit()

    def save_eval_results(self, results: list[EvalResult]) -> None:
        for r in results:
            self.save_eval_result(r)

    def get_results_for_trace(self, trace_id: str) -> list[EvalResult]:
        rows = self.conn.execute(
            "SELECT * FROM eval_results WHERE trace_id=?", (trace_id,)
        ).fetchall()
        return [self._row_to_eval_result(r) for r in rows]

    def get_results_for_eval(self, eval_id: str) -> list[EvalResult]:
        rows = self.conn.execute(
            "SELECT * FROM eval_results WHERE eval_id=?", (eval_id,)
        ).fetchall()
        return [self._row_to_eval_result(r) for r in rows]

    def _row_to_eval_result(self, row: sqlite3.Row) -> EvalResult:
        return EvalResult(
            eval_id=row["eval_id"], trace_id=row["trace_id"],
            score=row["score"], passed=bool(row["passed"]),
            details=json.loads(row["details"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )

    # ── Datasets ────────────────────────────────────────────

    def save_dataset(self, dataset: Dataset) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO datasets(id, name, version, trace_ids, labels, created_at, metadata) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                dataset.id, dataset.name, dataset.version,
                json.dumps(dataset.trace_ids), json.dumps(dataset.labels),
                dataset.created_at.isoformat(), json.dumps(dataset.metadata),
            ),
        )
        self.conn.commit()

    def get_dataset(self, dataset_id: str) -> Optional[Dataset]:
        row = self.conn.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        if row is None:
            return None
        return Dataset(
            id=row["id"], name=row["name"], version=row["version"],
            trace_ids=json.loads(row["trace_ids"]),
            labels=json.loads(row["labels"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            metadata=json.loads(row["metadata"]),
        )

    def list_datasets(self) -> list[Dataset]:
        rows = self.conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [
            Dataset(
                id=r["id"], name=r["name"], version=r["version"],
                trace_ids=json.loads(r["trace_ids"]),
                labels=json.loads(r["labels"]),
                created_at=datetime.fromisoformat(r["created_at"]),
                metadata=json.loads(r["metadata"]),
            )
            for r in rows
        ]

    # ── Score History ───────────────────────────────────────

    def save_score_record(self, record: ScoreRecord) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO score_history(agent_version, eval_id, avg_score, pass_rate, num_traces, timestamp) "
            "VALUES(?,?,?,?,?,?)",
            (
                record.agent_version, record.eval_id, record.avg_score,
                record.pass_rate, record.num_traces, record.timestamp.isoformat(),
            ),
        )
        self.conn.commit()

    def get_score_history(
        self, agent_version: Optional[str] = None, eval_id: Optional[str] = None
    ) -> list[ScoreRecord]:
        query = "SELECT * FROM score_history WHERE 1=1"
        params: list[Any] = []
        if agent_version:
            query += " AND agent_version=?"
            params.append(agent_version)
        if eval_id:
            query += " AND eval_id=?"
            params.append(eval_id)
        query += " ORDER BY timestamp ASC"
        rows = self.conn.execute(query, params).fetchall()
        return [
            ScoreRecord(
                agent_version=r["agent_version"], eval_id=r["eval_id"],
                avg_score=r["avg_score"], pass_rate=r["pass_rate"],
                num_traces=r["num_traces"],
                timestamp=datetime.fromisoformat(r["timestamp"]),
            )
            for r in rows
        ]

    def get_all_agent_versions(self) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT agent_version FROM score_history ORDER BY agent_version"
        ).fetchall()
        return [r[0] for r in rows]

    # ── Query helpers ───────────────────────────────────────

    def query_traces_sql(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self.conn.execute(sql, params).fetchall()

    def get_aggregate_scores(self, agent_version: Optional[str] = None) -> list[dict]:
        if agent_version:
            rows = self.conn.execute(
                """SELECT e.name, e.layer, AVG(r.score) as avg_score,
                   CAST(SUM(CASE WHEN r.passed THEN 1 ELSE 0 END) AS REAL) / COUNT(*) as pass_rate,
                   COUNT(*) as count
                   FROM eval_results r JOIN eval_defs e ON r.eval_id = e.id
                   JOIN traces t ON r.trace_id = t.id
                   WHERE t.agent_version = ?
                   GROUP BY e.id ORDER BY e.layer, e.name""",
                (agent_version,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """SELECT e.name, e.layer, AVG(r.score) as avg_score,
                   CAST(SUM(CASE WHEN r.passed THEN 1 ELSE 0 END) AS REAL) / COUNT(*) as pass_rate,
                   COUNT(*) as count
                   FROM eval_results r JOIN eval_defs e ON r.eval_id = e.id
                   GROUP BY e.id ORDER BY e.layer, e.name"""
            ).fetchall()
        return [dict(r) for r in rows]
