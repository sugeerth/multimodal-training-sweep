"""SQLite store for runs, metrics, and watchdog interventions.

A single connection is shared per process; SQLite serializes writes via its
own lock. The runner and watchdog open their own connections.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    attempt      INTEGER NOT NULL DEFAULT 1,
    config_json  TEXT NOT NULL,
    pid          INTEGER,
    status       TEXT NOT NULL DEFAULT 'pending',  -- pending|running|done|failed|killed
    started_at   REAL,
    ended_at     REAL,
    exit_code    INTEGER
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id       INTEGER NOT NULL,
    step         INTEGER NOT NULL,
    ts           REAL    NOT NULL,
    loss         REAL,
    accuracy     REAL,
    extra_json   TEXT,
    PRIMARY KEY (run_id, step),
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS interventions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id       INTEGER NOT NULL,
    ts           REAL    NOT NULL,
    reason       TEXT    NOT NULL,
    detail_json  TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_metrics_run ON metrics(run_id, step);
CREATE INDEX IF NOT EXISTS idx_runs_name ON runs(name);
"""


_local = threading.local()


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Return a per-thread connection. WAL keeps readers unblocked during writes."""
    conn = sqlite3.connect(str(db_path), timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.row_factory = sqlite3.Row
    return conn


def init(db_path: str | Path) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
    finally:
        conn.close()


def create_run(conn: sqlite3.Connection, name: str, config: dict, attempt: int = 1) -> int:
    cur = conn.execute(
        "INSERT INTO runs(name, attempt, config_json, status, started_at) "
        "VALUES (?, ?, ?, 'running', ?)",
        (name, attempt, json.dumps(config), time.time()),
    )
    return cur.lastrowid


def set_pid(conn: sqlite3.Connection, run_id: int, pid: int) -> None:
    conn.execute("UPDATE runs SET pid=? WHERE id=?", (pid, run_id))


def finish_run(conn: sqlite3.Connection, run_id: int, status: str, exit_code: int | None) -> None:
    conn.execute(
        "UPDATE runs SET status=?, exit_code=?, ended_at=? WHERE id=?",
        (status, exit_code, time.time(), run_id),
    )


def insert_metric(
    conn: sqlite3.Connection,
    run_id: int,
    step: int,
    loss: float | None,
    accuracy: float | None,
    extra: dict | None = None,
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO metrics(run_id, step, ts, loss, accuracy, extra_json) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (run_id, step, time.time(), loss, accuracy, json.dumps(extra) if extra else None),
    )


def log_intervention(conn: sqlite3.Connection, run_id: int, reason: str, detail: dict) -> None:
    conn.execute(
        "INSERT INTO interventions(run_id, ts, reason, detail_json) VALUES (?, ?, ?, ?)",
        (run_id, time.time(), reason, json.dumps(detail)),
    )


def latest_metric_ts(conn: sqlite3.Connection, run_id: int) -> float | None:
    row = conn.execute(
        "SELECT MAX(ts) AS ts FROM metrics WHERE run_id=? AND loss IS NOT NULL",
        (run_id,),
    ).fetchone()
    return row["ts"] if row and row["ts"] is not None else None


def active_runs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM runs WHERE status='running'").fetchall())


def all_runs(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("SELECT * FROM runs ORDER BY id").fetchall())


def metrics_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT step, ts, loss, accuracy FROM metrics WHERE run_id=? ORDER BY step",
            (run_id,),
        ).fetchall()
    )


def interventions_for_run(conn: sqlite3.Connection, run_id: int) -> list[sqlite3.Row]:
    return list(
        conn.execute(
            "SELECT ts, reason, detail_json FROM interventions WHERE run_id=? ORDER BY ts",
            (run_id,),
        ).fetchall()
    )
