"""Stall-detection watchdog.

Polls every `poll_interval` seconds. A run is "stalled" if it has been alive
for at least `stall_grace` seconds (so a slow startup doesn't trip the alarm)
AND its most recent loss metric is older than `stall_timeout` seconds.

On stall: SIGTERM the process, halve its batch_size (clamped at min_batch_size),
relaunch as a new attempt, and log an `interventions` row.

This module is process-local — it shares the runner's RunHandle list and uses
`runner.launch` / `runner.kill` directly.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import db, runner

log = logging.getLogger("orchestrator.watchdog")


@dataclass
class WatchdogConfig:
    poll_interval: float = 60.0       # seconds between polls
    stall_timeout: float = 5 * 60.0   # no loss update for 5 minutes => stall
    stall_grace: float = 60.0         # don't kill in the first minute (slow start)
    min_batch_size: int = 1
    max_attempts: int = 4             # bail out after this many relaunches


class Watchdog:
    def __init__(
        self,
        db_path: str | Path,
        handles: list[runner.RunHandle],
        config: WatchdogConfig,
        trainer: str,
        run_dir: str | Path = "runs",
        clock: Callable[[], float] = time.time,
    ):
        self.db_path = str(db_path)
        self.handles = handles  # mutated in place when we relaunch
        self.config = config
        self.trainer = trainer
        self.run_dir = run_dir
        self.clock = clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.config.poll_interval + 5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._poll_once()
            except Exception:
                log.exception("watchdog poll failed")
            self._stop.wait(self.config.poll_interval)

    # ----- public for tests -----

    def poll_once(self) -> list[runner.RunHandle]:
        """Run one poll cycle. Returns the list of handles that were relaunched."""
        return self._poll_once()

    def _poll_once(self) -> list[runner.RunHandle]:
        relaunched: list[runner.RunHandle] = []
        now = self.clock()
        for idx, handle in enumerate(list(self.handles)):
            if handle.finished:
                continue
            age = now - handle.started_at
            if age < self.config.stall_grace:
                continue
            since_metric = now - handle.last_metric_ts
            if since_metric < self.config.stall_timeout:
                continue

            # Stalled.
            log.warning(
                "[%s/attempt-%d] STALL detected: %.0fs since last loss (>%.0fs)",
                handle.name, handle.attempt, since_metric, self.config.stall_timeout,
            )
            new_handle = self._restart_with_halved_batch(handle, since_metric)
            if new_handle is not None:
                self.handles[idx] = new_handle
                relaunched.append(new_handle)
        return relaunched

    def _restart_with_halved_batch(
        self, handle: runner.RunHandle, since_metric: float
    ) -> runner.RunHandle | None:
        if handle.attempt >= self.config.max_attempts:
            log.error(
                "[%s] max_attempts=%d reached; giving up",
                handle.name, self.config.max_attempts,
            )
            runner.kill(handle)
            handle.finished = True
            return None

        old_bs = int(handle.config.get("batch_size", 1))
        new_bs = max(self.config.min_batch_size, old_bs // 2)
        new_config = dict(handle.config)
        new_config["batch_size"] = new_bs

        # Log the intervention against the OLD run before tearing it down so the
        # row references the run that actually stalled.
        conn = db.connect(self.db_path)
        try:
            db.log_intervention(
                conn,
                handle.run_id,
                reason="stall_recovery",
                detail={
                    "since_metric_seconds": since_metric,
                    "stall_timeout_seconds": self.config.stall_timeout,
                    "old_batch_size": old_bs,
                    "new_batch_size": new_bs,
                    "attempt": handle.attempt,
                    "next_attempt": handle.attempt + 1,
                },
            )
        finally:
            conn.close()

        runner.kill(handle)
        handle.finished = True

        log.info(
            "[%s] relaunching attempt-%d with batch_size %d -> %d",
            handle.name, handle.attempt + 1, old_bs, new_bs,
        )
        return runner.launch(
            db_path=self.db_path,
            name=handle.name,
            config=new_config,
            trainer=self.trainer,
            attempt=handle.attempt + 1,
            run_dir=self.run_dir,
        )
