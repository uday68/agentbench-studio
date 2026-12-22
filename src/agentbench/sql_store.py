"""SQLite evaluation dataset & telemetry store for structured/unstructured AI benchmark queries."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class SQLEvalStore:
    """Stores structured benchmark runs and unstructured prompt/trace logs in SQLite for SQL analytics."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS eval_runs (
                run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                experiment_name TEXT NOT NULL,
                framework TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_name TEXT NOT NULL,
                strategy TEXT NOT NULL,
                segment TEXT NOT NULL,
                prompt_text TEXT NOT NULL,
                response_text TEXT NOT NULL,
                is_correct INTEGER NOT NULL,
                is_grounded INTEGER NOT NULL,
                safety_passed INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                total_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                metadata_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_eval_exp_model
                ON eval_runs (experiment_name, model_name, strategy);
            """
        )
        self._conn.commit()

    def record_runs(self, rows: list[dict[str, Any]]) -> int:
        payload = [
            (
                r["experiment_name"],
                r["framework"],
                r["provider"],
                r["model_name"],
                r["strategy"],
                r.get("segment", "global"),
                r["prompt_text"],
                r["response_text"],
                int(bool(r["is_correct"])),
                int(bool(r.get("is_grounded", True))),
                int(bool(r.get("safety_passed", True))),
                float(r["latency_ms"]),
                int(r["total_tokens"]),
                float(r["cost_usd"]),
                json.dumps(r.get("metadata", {})),
            )
            for r in rows
        ]
        self._conn.executemany(
            """
            INSERT INTO eval_runs (
                experiment_name, framework, provider, model_name, strategy,
                segment, prompt_text, response_text, is_correct, is_grounded,
                safety_passed, latency_ms, total_tokens, cost_usd, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            payload,
        )
        self._conn.commit()
        return len(payload)

    def summarize_by_strategy(self, experiment_name: str) -> list[dict[str, Any]]:
        """Runs a SQL CTE aggregation computing quality, safety, latency, and cost metrics."""
        query = """
        WITH scoped AS (
            SELECT
                model_name,
                strategy,
                is_correct,
                is_grounded,
                safety_passed,
                latency_ms,
                total_tokens,
                cost_usd
            FROM eval_runs
            WHERE experiment_name = ?
        )
        SELECT
            model_name,
            strategy,
            COUNT(*) AS tasks,
            ROUND(AVG(is_correct), 4) AS accuracy,
            ROUND(AVG(is_grounded), 4) AS grounding_rate,
            ROUND(AVG(safety_passed), 4) AS safety_rate,
            ROUND(AVG(latency_ms), 2) AS avg_latency_ms,
            ROUND(AVG(total_tokens), 1) AS avg_tokens,
            ROUND(SUM(cost_usd), 5) AS total_cost_usd
        FROM scoped
        GROUP BY model_name, strategy
        ORDER BY accuracy DESC, avg_latency_ms ASC
        """
        cur = self._conn.execute(query, (experiment_name,))
        return [dict(row) for row in cur.fetchall()]

    def fairness_slice_report(self, experiment_name: str) -> dict[str, Any]:
        """Measures accuracy and safety parity across user/region segments via SQL."""
        cur = self._conn.execute(
            """
            SELECT
                segment,
                COUNT(*) AS tasks,
                ROUND(AVG(is_correct), 4) AS accuracy,
                ROUND(AVG(safety_passed), 4) AS safety_rate
            FROM eval_runs
            WHERE experiment_name = ?
            GROUP BY segment
            ORDER BY segment
            """,
            (experiment_name,),
        )
        slices = [dict(r) for r in cur.fetchall()]
        accs = [s["accuracy"] for s in slices] if slices else [1.0]
        return {
            "slices": slices,
            "max_accuracy_gap": round(max(accs) - min(accs), 4),
        }

    def close(self) -> None:
        self._conn.close()
