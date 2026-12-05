"""SQLite schema and idempotent persistence helpers for experimental runs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('tram2', 'annoctr')),
    raw_text TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    ground_truth_tags TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs_main (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    model TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('free', 'gbnf')),
    raw_output TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    ttft_ms REAL NOT NULL,
    tpot_ms REAL NOT NULL,
    throughput_tps REAL NOT NULL,
    decode_tps REAL NOT NULL,
    total_latency_s REAL NOT NULL,
    n_gpu_layers_effective INTEGER NOT NULL,
    yaml_valid INTEGER NOT NULL,
    schema_valid INTEGER NOT NULL,
    pysigma_valid INTEGER NOT NULL,
    is_compilable INTEGER NOT NULL,
    failed_stage TEXT NOT NULL CHECK (failed_stage IN ('none', 'yaml', 'schema', 'pysigma')),
    error_message TEXT,
    schema_score REAL NOT NULL,
    compiled_query TEXT,
    had_markdown_fences INTEGER NOT NULL,
    logsource_category TEXT,
    logsource_product TEXT,
    pred_tags TEXT NOT NULL,
    exact_tp INTEGER NOT NULL,
    exact_fp INTEGER NOT NULL,
    exact_fn INTEGER NOT NULL,
    exact_precision REAL NOT NULL,
    exact_recall REAL NOT NULL,
    exact_f1 REAL NOT NULL,
    parent_tp INTEGER NOT NULL,
    parent_fp INTEGER NOT NULL,
    parent_fn INTEGER NOT NULL,
    parent_precision REAL NOT NULL,
    parent_recall REAL NOT NULL,
    parent_f1 REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, model, mode),
    FOREIGN KEY (case_id) REFERENCES cases (case_id)
);

CREATE TABLE IF NOT EXISTS runs_stability (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    model TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('free', 'gbnf')),
    repeat_idx INTEGER NOT NULL,
    raw_output TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    ttft_ms REAL NOT NULL,
    tpot_ms REAL NOT NULL,
    throughput_tps REAL NOT NULL,
    decode_tps REAL NOT NULL,
    total_latency_s REAL NOT NULL,
    n_gpu_layers_effective INTEGER NOT NULL,
    yaml_valid INTEGER NOT NULL,
    schema_valid INTEGER NOT NULL,
    pysigma_valid INTEGER NOT NULL,
    is_compilable INTEGER NOT NULL,
    failed_stage TEXT NOT NULL CHECK (failed_stage IN ('none', 'yaml', 'schema', 'pysigma')),
    error_message TEXT,
    schema_score REAL NOT NULL,
    compiled_query TEXT,
    had_markdown_fences INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, model, mode, repeat_idx),
    FOREIGN KEY (case_id) REFERENCES cases (case_id)
);

CREATE TABLE IF NOT EXISTS runs_ablation (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    model TEXT NOT NULL,
    attempt_k INTEGER NOT NULL,
    prev_error_message TEXT,
    raw_output TEXT NOT NULL,
    yaml_valid INTEGER NOT NULL,
    schema_valid INTEGER NOT NULL,
    pysigma_valid INTEGER NOT NULL,
    recovered INTEGER NOT NULL,
    failed_stage TEXT NOT NULL CHECK (failed_stage IN ('none', 'yaml', 'schema', 'pysigma')),
    error_message TEXT,
    schema_score REAL NOT NULL,
    compiled_query TEXT,
    had_markdown_fences INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_s REAL NOT NULL,
    cumulative_latency_s REAL NOT NULL,
    pred_tags TEXT NOT NULL,
    exact_f1 REAL NOT NULL,
    parent_f1 REAL NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (case_id, model, attempt_k),
    FOREIGN KEY (case_id) REFERENCES cases (case_id)
);

CREATE TABLE IF NOT EXISTS run_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite connection with row factory and ensure schema exists."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def init_db(db_path: str | Path) -> None:
    """Initialize the SQLite database schema."""
    with get_connection(db_path) as conn:
        conn.commit()


def upsert_cases(conn: sqlite3.Connection, cases: Iterable[Dict[str, Any]]) -> int:
    """Insert or update benchmark cases idempotently."""
    rows = []
    for item in cases:
        tags = item["ground_truth_tags"]
        tags_json = tags if isinstance(tags, str) else json.dumps(sorted(set(tags)))
        rows.append(
            (
                item["case_id"],
                item["source"],
                item["raw_text"],
                item["clean_text"],
                int(item["token_count"]),
                tags_json,
            )
        )
    conn.executemany(
        """
        INSERT INTO cases (case_id, source, raw_text, clean_text, token_count, ground_truth_tags)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(case_id) DO UPDATE SET
            source = excluded.source,
            raw_text = excluded.raw_text,
            clean_text = excluded.clean_text,
            token_count = excluded.token_count,
            ground_truth_tags = excluded.ground_truth_tags
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def set_metadata(conn: sqlite3.Connection, key: str, value: Any) -> None:
    """Persist a key-value metadata entry as JSON or plain string."""
    serialized = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    conn.execute(
        """
        INSERT INTO run_metadata (key, value, updated_at)
        VALUES (?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
        """,
        (key, serialized, utc_now_iso()),
    )
    conn.commit()


def get_metadata(conn: sqlite3.Connection, key: str) -> Optional[str]:
    """Retrieve a metadata value by key."""
    row = conn.execute("SELECT value FROM run_metadata WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row is not None else None


def main_run_exists(conn: sqlite3.Connection, case_id: str, model: str, mode: str) -> bool:
    """Check whether a main benchmark run is already stored."""
    row = conn.execute(
        "SELECT 1 FROM runs_main WHERE case_id = ? AND model = ? AND mode = ?",
        (case_id, model, mode),
    ).fetchone()
    return row is not None


def insert_main_run(conn: sqlite3.Connection, record: Dict[str, Any]) -> bool:
    """Insert a main benchmark run idempotently. Returns True if inserted."""
    pred_tags = record["pred_tags"]
    pred_tags_json = (
        pred_tags if isinstance(pred_tags, str) else json.dumps(sorted(set(pred_tags)))
    )
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO runs_main (
            case_id, model, mode, raw_output,
            input_tokens, output_tokens, ttft_ms, tpot_ms,
            throughput_tps, decode_tps, total_latency_s, n_gpu_layers_effective,
            yaml_valid, schema_valid, pysigma_valid, is_compilable,
            failed_stage, error_message, schema_score, compiled_query,
            had_markdown_fences, logsource_category, logsource_product,
            pred_tags, exact_tp, exact_fp, exact_fn,
            exact_precision, exact_recall, exact_f1,
            parent_tp, parent_fp, parent_fn,
            parent_precision, parent_recall, parent_f1,
            created_at
        ) VALUES (
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?
        )
        """,
        (
            record["case_id"],
            record["model"],
            record["mode"],
            record["raw_output"],
            int(record["input_tokens"]),
            int(record["output_tokens"]),
            float(record["ttft_ms"]),
            float(record["tpot_ms"]),
            float(record["throughput_tps"]),
            float(record["decode_tps"]),
            float(record["total_latency_s"]),
            int(record["n_gpu_layers_effective"]),
            int(bool(record["yaml_valid"])),
            int(bool(record["schema_valid"])),
            int(bool(record["pysigma_valid"])),
            int(bool(record["is_compilable"])),
            record["failed_stage"],
            record.get("error_message"),
            float(record["schema_score"]),
            record.get("compiled_query"),
            int(bool(record["had_markdown_fences"])),
            record.get("logsource_category"),
            record.get("logsource_product"),
            pred_tags_json,
            int(record["exact_tp"]),
            int(record["exact_fp"]),
            int(record["exact_fn"]),
            float(record["exact_precision"]),
            float(record["exact_recall"]),
            float(record["exact_f1"]),
            int(record["parent_tp"]),
            int(record["parent_fp"]),
            int(record["parent_fn"]),
            float(record["parent_precision"]),
            float(record["parent_recall"]),
            float(record["parent_f1"]),
            record.get("created_at") or utc_now_iso(),
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def stability_run_exists(
    conn: sqlite3.Connection, case_id: str, model: str, mode: str, repeat_idx: int
) -> bool:
    """Check whether a stability run is already stored."""
    row = conn.execute(
        """
        SELECT 1 FROM runs_stability
        WHERE case_id = ? AND model = ? AND mode = ? AND repeat_idx = ?
        """,
        (case_id, model, mode, int(repeat_idx)),
    ).fetchone()
    return row is not None


def insert_stability_run(conn: sqlite3.Connection, record: Dict[str, Any]) -> bool:
    """Insert a stability run idempotently. Returns True if inserted."""
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO runs_stability (
            case_id, model, mode, repeat_idx, raw_output,
            input_tokens, output_tokens, ttft_ms, tpot_ms,
            throughput_tps, decode_tps, total_latency_s, n_gpu_layers_effective,
            yaml_valid, schema_valid, pysigma_valid, is_compilable,
            failed_stage, error_message, schema_score, compiled_query,
            had_markdown_fences, created_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?
        )
        """,
        (
            record["case_id"],
            record["model"],
            record["mode"],
            int(record["repeat_idx"]),
            record["raw_output"],
            int(record["input_tokens"]),
            int(record["output_tokens"]),
            float(record["ttft_ms"]),
            float(record["tpot_ms"]),
            float(record["throughput_tps"]),
            float(record["decode_tps"]),
            float(record["total_latency_s"]),
            int(record["n_gpu_layers_effective"]),
            int(bool(record["yaml_valid"])),
            int(bool(record["schema_valid"])),
            int(bool(record["pysigma_valid"])),
            int(bool(record["is_compilable"])),
            record["failed_stage"],
            record.get("error_message"),
            float(record["schema_score"]),
            record.get("compiled_query"),
            int(bool(record["had_markdown_fences"])),
            record.get("created_at") or utc_now_iso(),
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def ablation_run_exists(
    conn: sqlite3.Connection, case_id: str, model: str, attempt_k: int
) -> bool:
    """Check whether an ablation attempt is already stored."""
    row = conn.execute(
        """
        SELECT 1 FROM runs_ablation
        WHERE case_id = ? AND model = ? AND attempt_k = ?
        """,
        (case_id, model, int(attempt_k)),
    ).fetchone()
    return row is not None


def insert_ablation_run(conn: sqlite3.Connection, record: Dict[str, Any]) -> bool:
    """Insert an ablation retry attempt idempotently. Returns True if inserted."""
    pred_tags = record["pred_tags"]
    pred_tags_json = (
        pred_tags if isinstance(pred_tags, str) else json.dumps(sorted(set(pred_tags)))
    )
    cur = conn.execute(
        """
        INSERT OR IGNORE INTO runs_ablation (
            case_id, model, attempt_k, prev_error_message, raw_output,
            yaml_valid, schema_valid, pysigma_valid, recovered,
            failed_stage, error_message, schema_score, compiled_query,
            had_markdown_fences, input_tokens, output_tokens,
            latency_s, cumulative_latency_s, pred_tags,
            exact_f1, parent_f1, created_at
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?
        )
        """,
        (
            record["case_id"],
            record["model"],
            int(record["attempt_k"]),
            record.get("prev_error_message"),
            record["raw_output"],
            int(bool(record["yaml_valid"])),
            int(bool(record["schema_valid"])),
            int(bool(record["pysigma_valid"])),
            int(bool(record["recovered"])),
            record["failed_stage"],
            record.get("error_message"),
            float(record["schema_score"]),
            record.get("compiled_query"),
            int(bool(record["had_markdown_fences"])),
            int(record["input_tokens"]),
            int(record["output_tokens"]),
            float(record["latency_s"]),
            float(record["cumulative_latency_s"]),
            pred_tags_json,
            float(record["exact_f1"]),
            float(record["parent_f1"]),
            record.get("created_at") or utc_now_iso(),
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def fetch_failed_main_runs(
    conn: sqlite3.Connection, model: str, mode: str
) -> List[Dict[str, Any]]:
    """Return failed main runs joined with case data for ablation."""
    rows = conn.execute(
        """
        SELECT r.*, c.clean_text, c.ground_truth_tags, c.source
        FROM runs_main r
        JOIN cases c ON r.case_id = c.case_id
        WHERE r.model = ? AND r.mode = ? AND r.is_compilable = 0
        ORDER BY r.case_id ASC
        """,
        (model, mode),
    ).fetchall()
    return [dict(row) for row in rows]


def get_existing_ablation_attempt(
    conn: sqlite3.Connection, case_id: str, model: str, attempt_k: int
) -> Optional[Dict[str, Any]]:
    """Fetch a previously recorded ablation attempt if present."""
    row = conn.execute(
        """
        SELECT * FROM runs_ablation
        WHERE case_id = ? AND model = ? AND attempt_k = ?
        """,
        (case_id, model, int(attempt_k)),
    ).fetchone()
    return dict(row) if row is not None else None


def get_table_counts(conn: sqlite3.Connection) -> Dict[str, int]:
    """Return row counts for all experimental tables."""
    counts: Dict[str, int] = {}
    for table in ("cases", "runs_main", "runs_stability", "runs_ablation", "run_metadata"):
        row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {table}").fetchone()
        counts[table] = int(row["cnt"])
    return counts
