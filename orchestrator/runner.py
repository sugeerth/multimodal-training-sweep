"""Subprocess-backed training runner.

Each variant runs as a `python3 -u <trainer> <config-json>` subprocess. Trainers
contract: emit one JSON object per line on stdout, e.g.
    {"step": 12, "loss": 1.42, "accuracy": 0.31}
Anything that doesn't parse as JSON is treated as free-form log output and
forwarded to the runner's logger.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import db

log = logging.getLogger("orchestrator.runner")


@dataclass
class RunHandle:
    """Mutable state for a single training attempt."""
    name: str
    config: dict
    attempt: int = 1
    run_id: int | None = None
    proc: subprocess.Popen | None = None
    reader_thread: threading.Thread | None = None
    started_at: float = field(default_factory=time.time)
    last_metric_ts: float = field(default_factory=time.time)
    last_step: int = -1
    finished: bool = False
    exit_code: int | None = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None


def _build_cmd(trainer: str, config: dict) -> list[str]:
    return [sys.executable, "-u", trainer, json.dumps(config)]


def launch(
    db_path: str | Path,
    name: str,
    config: dict,
    trainer: str,
    attempt: int = 1,
    run_dir: str | Path = "runs",
) -> RunHandle:
    """Launch a training subprocess and start a metrics-reader thread.

    The reader thread owns its own DB connection (SQLite refuses cross-thread use).
    """
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(run_dir) / f"{name}.attempt{attempt}.log"

    conn = db.connect(db_path)
    try:
        run_id = db.create_run(conn, name, config, attempt=attempt)
    finally:
        conn.close()

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    # Surface the run_id to the trainer so it can include it in logs if it wants.
    env["ORCHESTRATOR_RUN_ID"] = str(run_id)

    cmd = _build_cmd(trainer, config)
    log.info("[%s/attempt-%d] launching: %s", name, attempt, " ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        bufsize=1,  # line-buffered
    )

    handle = RunHandle(name=name, config=config, attempt=attempt, run_id=run_id, proc=proc)

    conn2 = db.connect(db_path)
    try:
        db.set_pid(conn2, run_id, proc.pid)
    finally:
        conn2.close()

    reader = threading.Thread(
        target=_read_loop,
        args=(handle, db_path, log_path),
        name=f"reader-{name}-{attempt}",
        daemon=True,
    )
    reader.start()
    handle.reader_thread = reader
    return handle


def _read_loop(handle: RunHandle, db_path: str | Path, log_path: Path) -> None:
    """Stream the subprocess' stdout, parse JSON metric lines, persist to db."""
    conn = db.connect(db_path)
    try:
        with open(log_path, "w", buffering=1) as raw_log:
            assert handle.proc is not None and handle.proc.stdout is not None
            for line in handle.proc.stdout:
                line = line.rstrip("\n")
                raw_log.write(line + "\n")
                metric = _try_parse_metric(line)
                if metric is None:
                    log.debug("[%s] %s", handle.name, line)
                    continue
                step = int(metric.get("step", handle.last_step + 1))
                loss = metric.get("loss")
                acc = metric.get("accuracy")
                extras = {k: v for k, v in metric.items() if k not in {"step", "loss", "accuracy"}}
                try:
                    db.insert_metric(
                        conn, handle.run_id, step,
                        float(loss) if loss is not None else None,
                        float(acc) if acc is not None else None,
                        extras or None,
                    )
                except Exception as e:
                    log.warning("[%s] failed to persist metric step=%s: %s", handle.name, step, e)
                handle.last_step = step
                if loss is not None:
                    handle.last_metric_ts = time.time()

        rc = handle.proc.wait()
        handle.exit_code = rc
        handle.finished = True
        status = "done" if rc == 0 else ("killed" if rc < 0 else "failed")
        db.finish_run(conn, handle.run_id, status, rc)
        log.info("[%s/attempt-%d] finished status=%s code=%s", handle.name, handle.attempt, status, rc)
    finally:
        conn.close()


def _try_parse_metric(line: str) -> Optional[dict]:
    line = line.strip()
    if not line or line[0] != "{":
        return None
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) and "step" in data else None


def kill(handle: RunHandle, grace_seconds: float = 5.0) -> None:
    """Send SIGTERM, then SIGKILL if the process doesn't exit in time."""
    proc = handle.proc
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=grace_seconds)
    except ProcessLookupError:
        pass


def wait_all(handles: list[RunHandle], poll_interval: float = 0.5) -> None:
    """Block until every subprocess has finished and its reader thread has drained."""
    while True:
        if all(h.finished for h in handles):
            break
        time.sleep(poll_interval)
    for h in handles:
        if h.reader_thread is not None:
            h.reader_thread.join(timeout=5)
