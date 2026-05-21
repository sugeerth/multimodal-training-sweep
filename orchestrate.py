#!/usr/bin/env python3
"""Parallel training orchestrator CLI.

    python3 orchestrate.py --experiments experiments.yaml --max-parallel 4

Reads variants from the YAML, launches up to --max-parallel as subprocesses,
runs the watchdog alongside, then renders a dashboard and (optionally) deploys
to GitHub Pages.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import yaml

from orchestrator import analyst, db, deploy, runner, watchdog


def _load_experiments(path: str) -> tuple[dict, list[dict]]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    defaults = cfg.get("defaults", {}) or {}
    variants = cfg.get("variants", []) or []
    merged = []
    for v in variants:
        m = {**defaults, **v}
        if "name" not in m:
            raise ValueError(f"variant missing name: {v}")
        merged.append(m)
    return defaults, merged


def _next_pending(pending: list[dict], active: list[runner.RunHandle], cap: int) -> dict | None:
    live = sum(1 for h in active if not h.finished)
    if live >= cap or not pending:
        return None
    return pending.pop(0)


def main() -> int:
    p = argparse.ArgumentParser(description="Parallel multimodal-LLM training orchestrator")
    p.add_argument("--experiments", required=True, help="path to experiments.yaml")
    p.add_argument("--max-parallel", type=int, default=4)
    p.add_argument("--db", default="runs.db", help="SQLite path for metrics")
    p.add_argument("--out", default="docs", help="dashboard output directory")
    p.add_argument("--run-dir", default="runs", help="per-run log directory")
    p.add_argument("--poll-interval", type=float, default=60.0,
                   help="watchdog poll interval (seconds)")
    p.add_argument("--stall-timeout", type=float, default=5 * 60.0,
                   help="kill+halve+relaunch if no loss update for this long (seconds)")
    p.add_argument("--max-attempts", type=int, default=4,
                   help="give up on a variant after this many relaunches")
    p.add_argument("--no-watchdog", action="store_true", help="skip watchdog (tests/debug)")
    p.add_argument("--no-deploy", action="store_true", help="skip git commit/push")
    p.add_argument("--deploy-branch", default="main",
                   help="branch to push the dashboard to (use gh-pages for orphan branch)")
    p.add_argument("--no-push", action="store_true", help="commit but don't push")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("orchestrate")

    db.init(args.db)
    _, variants = _load_experiments(args.experiments)
    log.info("loaded %d variants from %s", len(variants), args.experiments)

    pending = list(variants)
    active: list[runner.RunHandle] = []

    # Prime the pool.
    while True:
        nxt = _next_pending(pending, active, args.max_parallel)
        if nxt is None:
            break
        trainer = nxt.get("trainer", "trainers/multimodal_train.py")
        active.append(runner.launch(args.db, nxt["name"], nxt, trainer, run_dir=args.run_dir))

    # Watchdog.
    wd = None
    if not args.no_watchdog and active:
        wd_cfg = watchdog.WatchdogConfig(
            poll_interval=args.poll_interval,
            stall_timeout=args.stall_timeout,
            max_attempts=args.max_attempts,
        )
        # All variants share a trainer (taken from defaults); the watchdog uses
        # this when relaunching. In practice variants use the same trainer.
        trainer = variants[0].get("trainer", "trainers/multimodal_train.py")
        wd = watchdog.Watchdog(args.db, active, wd_cfg, trainer=trainer, run_dir=args.run_dir)
        wd.start()
        log.info("watchdog started (poll=%.0fs, stall_timeout=%.0fs)",
                 args.poll_interval, args.stall_timeout)

    # Drain: feed pending variants in as slots free up, then wait for the rest.
    try:
        while True:
            # Top up from pending if any slots opened.
            while True:
                nxt = _next_pending(pending, active, args.max_parallel)
                if nxt is None:
                    break
                trainer = nxt.get("trainer", "trainers/multimodal_train.py")
                active.append(runner.launch(args.db, nxt["name"], nxt, trainer, run_dir=args.run_dir))
            if all(h.finished for h in active) and not pending:
                break
            time.sleep(1.0)
    finally:
        if wd is not None:
            wd.stop()

    runner.wait_all(active)
    log.info("all runs finished — generating dashboard")

    result = analyst.analyze(args.db, args.out)
    log.info("verdict: %s", result["verdict"][:200])

    if not args.no_deploy:
        try:
            deploy.deploy(
                Path.cwd(),
                docs_dir=args.out,
                push=not args.no_push,
                branch=args.deploy_branch,
            )
        except Exception:
            log.exception("deploy failed (continuing)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
