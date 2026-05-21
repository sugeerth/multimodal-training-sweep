"""Watchdog stall-recovery tests.

Strategy: spawn a trainer that emits a few metrics and then stalls (the
trainer's `stall_after` config field is exactly the test hook). Force the
watchdog's clock forward past `stall_timeout`, run one poll cycle, and verify:

  1. The original run was killed (status != 'running').
  2. An `interventions` row was logged with reason='stall_recovery'.
  3. A new attempt-2 run exists with batch_size halved.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from orchestrator import db, runner, watchdog


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER = str(REPO_ROOT / "trainers" / "multimodal_train.py")


def _wait_for_metrics(db_path: str, run_id: int, min_count: int, timeout: float = 10.0) -> int:
    """Block until at least `min_count` metric rows exist for run_id."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        conn = db.connect(db_path)
        try:
            (count,) = conn.execute(
                "SELECT COUNT(*) FROM metrics WHERE run_id=?", (run_id,)
            ).fetchone()
        finally:
            conn.close()
        if count >= min_count:
            return count
        time.sleep(0.1)
    raise AssertionError(
        f"run_id={run_id} did not reach {min_count} metrics within {timeout}s"
    )


def test_watchdog_relaunches_stalled_run_with_halved_batch(tmp_path):
    db_path = tmp_path / "runs.db"
    run_dir = tmp_path / "runs"
    db.init(db_path)

    # Trainer config: stall after 3 steps. step_seconds is small so the run
    # produces metrics quickly. batch_size=8 so we can verify the halving.
    config = {
        "name": "stallbot",
        "model": "test/stub",
        "steps": 200,
        "batch_size": 8,
        "lr": 1e-4,
        "seed": 42,
        "log_every": 1,
        "step_seconds": 0.05,
        "stall_after": 3,
    }

    handle = runner.launch(
        db_path=str(db_path),
        name="stallbot",
        config=config,
        trainer=TRAINER,
        attempt=1,
        run_dir=str(run_dir),
    )
    handles = [handle]

    # Wait for the run to actually emit some metrics before stalling.
    _wait_for_metrics(str(db_path), handle.run_id, min_count=2, timeout=10.0)

    # Build a watchdog with a fake clock so we can jump time forward without
    # waiting 5 minutes.
    fake_now = [time.time()]

    def clock() -> float:
        return fake_now[0]

    cfg = watchdog.WatchdogConfig(
        poll_interval=1.0,
        stall_timeout=2.0,   # tight, the fake clock makes this irrelevant in practice
        stall_grace=0.0,
        min_batch_size=1,
        max_attempts=4,
    )
    wd = watchdog.Watchdog(
        db_path=str(db_path),
        handles=handles,
        config=cfg,
        trainer=TRAINER,
        run_dir=str(run_dir),
        clock=clock,
    )

    # Jump well past both stall_grace and stall_timeout.
    fake_now[0] = handle.last_metric_ts + 999.0

    relaunched = wd.poll_once()

    try:
        assert len(relaunched) == 1, "watchdog should have relaunched the stalled run"
        new_handle = relaunched[0]

        # The handle list should have been mutated in place.
        assert handles[0] is new_handle
        assert new_handle.attempt == 2
        assert new_handle.config["batch_size"] == 4, \
            "batch_size should be halved from 8 to 4"
        assert new_handle.run_id != handle.run_id

        # Original run should now be marked finished/killed.
        conn = db.connect(str(db_path))
        try:
            old_row = conn.execute(
                "SELECT status FROM runs WHERE id=?", (handle.run_id,)
            ).fetchone()
            assert old_row is not None
            # Status was 'running'; runner.kill + the reader thread will flip it
            # to 'killed' or 'failed'. Either way, not 'running' is the invariant.
            assert old_row["status"] != "running" or handle.proc.poll() is not None

            # Intervention logged against the OLD run.
            interventions = list(conn.execute(
                "SELECT reason, detail_json FROM interventions WHERE run_id=?",
                (handle.run_id,),
            ).fetchall())
            assert len(interventions) == 1
            assert interventions[0]["reason"] == "stall_recovery"
            import json
            detail = json.loads(interventions[0]["detail_json"])
            assert detail["old_batch_size"] == 8
            assert detail["new_batch_size"] == 4
            assert detail["next_attempt"] == 2

            # New run row exists with attempt=2.
            new_row = conn.execute(
                "SELECT name, attempt, status FROM runs WHERE id=?",
                (new_handle.run_id,),
            ).fetchone()
            assert new_row["name"] == "stallbot"
            assert new_row["attempt"] == 2
        finally:
            conn.close()
    finally:
        # Clean up: kill whatever's still running.
        for h in handles:
            runner.kill(h)


def test_watchdog_respects_max_attempts(tmp_path):
    """Once attempt == max_attempts, watchdog stops relaunching."""
    db_path = tmp_path / "runs.db"
    run_dir = tmp_path / "runs"
    db.init(db_path)

    config = {
        "name": "stallbot2", "model": "test/stub",
        "steps": 200, "batch_size": 8, "lr": 1e-4,
        "seed": 0, "log_every": 1, "step_seconds": 0.05,
        "stall_after": 2,
    }
    handle = runner.launch(str(db_path), "stallbot2", config, TRAINER, attempt=3, run_dir=str(run_dir))
    handles = [handle]
    _wait_for_metrics(str(db_path), handle.run_id, min_count=2, timeout=10.0)

    fake_now = [time.time()]
    cfg = watchdog.WatchdogConfig(
        poll_interval=1.0, stall_timeout=2.0, stall_grace=0.0,
        min_batch_size=1, max_attempts=3,
    )
    wd = watchdog.Watchdog(
        str(db_path), handles, cfg,
        trainer=TRAINER, run_dir=str(run_dir), clock=lambda: fake_now[0],
    )
    fake_now[0] = handle.last_metric_ts + 999.0
    relaunched = wd.poll_once()

    try:
        assert relaunched == [], "should not relaunch when attempt >= max_attempts"
        # The original handle should be marked finished by the watchdog.
        assert handles[0].finished is True
    finally:
        runner.kill(handle)
