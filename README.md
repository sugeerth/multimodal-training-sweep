# Multimodal Training Sweep

> A parallel multimodal-LLM training-sweep orchestrator with watchdog crash recovery and automatic deployment.

## Overview

This project sweeps small, laptop-fittable multimodal LLM variants in parallel
and turns each run's metric stream into a single comparison dashboard. A
watchdog detects stalled runs and automatically recovers them by halving the
batch size and relaunching, while Claude writes a verdict on the best variant.
Results auto-publish to GitHub Pages.

## Features

- Parallel training sweep across multiple multimodal-LLM variants, with a configurable cap on concurrent subprocesses.
- Watchdog crash/stall recovery: detects no-progress runs, kills them, halves the batch size, and relaunches up to a retry limit.
- SQLite-backed (WAL mode) tracking of runs, metrics, and interventions.
- Auto-generated comparison dashboard with plots and a summary table.
- Claude-written verdict on the best variant, with a deterministic fallback when no API key is set.
- Automatic commit/push and GitHub Pages deployment of the dashboard.
- Simple trainer contract — any process emitting one JSON metric line per step plugs in.

## Tech Stack

- Python
- PyYAML (sweep config)
- Anthropic API (Claude verdict)
- matplotlib (dashboard plots)
- SQLite
- pytest

## Getting Started

```sh
pip install -r requirements.txt          # pyyaml, matplotlib, anthropic, pytest
export ANTHROPIC_API_KEY=...               # optional — falls back to deterministic verdict
python3 orchestrate.py --experiments experiments.yaml --max-parallel 4
```

The dashboard lands in `docs/index.html`. Per-run logs go to `runs/`. Metrics
go to `runs.db` (SQLite, WAL mode).

Run the tests:

```sh
python3 -m pytest tests/ -v
```

## Project Layout

```
orchestrate.py             # CLI entrypoint
experiments.yaml           # variant sweep config
orchestrator/
  db.py                    # SQLite schema + helpers (runs, metrics, interventions)
  runner.py                # subprocess launcher, parses JSON metric lines
  watchdog.py              # stall detection + kill+halve+relaunch
  analyst.py               # plots, comparison table, Claude verdict, dashboard
  deploy.py                # auto-commit + push to gh-pages or main
trainers/
  multimodal_train.py      # stub trainer (replace body for real training)
tests/
  test_watchdog.py         # verifies stall recovery
.github/workflows/
  pages.yml                # builds Pages from docs/
```

## CLI

```
--experiments PATH         experiments.yaml (required)
--max-parallel N           cap concurrent training subprocesses (default 4)
--db PATH                  SQLite path (default runs.db)
--out DIR                  dashboard output dir (default docs)
--run-dir DIR              per-run log dir (default runs)
--poll-interval SECS       watchdog poll cadence (default 60)
--stall-timeout SECS       no-loss window that triggers kill+halve (default 300)
--max-attempts N           give up after this many relaunches (default 4)
--no-watchdog              disable stall detection (debug)
--no-deploy                skip git commit/push
--deploy-branch BRANCH     where to push the dashboard (default main; or gh-pages)
--no-push                  commit but don't push
-v / --verbose             debug logging
```

## Trainer Contract

Each trainer is `python3 -u <trainer> <json-config>`. It must emit one JSON
object per line on stdout, with at least a `step` field plus optional `loss`
and `accuracy`. Anything else on stdout is treated as free-form log output.

```json
{"step": 12, "loss": 1.42, "accuracy": 0.31}
```

The included `trainers/multimodal_train.py` is a stub that simulates a
realistic loss curve so the orchestrator can be tested without a GPU. Replace
the body of `train()` with a real loop when you wire up SmolVLM / moondream2 /
TinyLLaVA / etc. — the orchestrator only cares about the metric stream and the
process exit code. Hardware detection follows the project convention:
CUDA -> MPS -> CPU.

## Variants

Edit `experiments.yaml`. Each variant gets its own subprocess. The defaults
target Apple Silicon laptops (16GB unified memory):

| variant         | params | notes                     |
| --------------- | ------ | ------------------------- |
| `smolvlm-256m`  | 256M   | smallest, runs at batch 8 |
| `smolvlm-500m`  | 500M   | mid-size, batch 4         |
| `moondream2`    | 1.86B  | tight on 16GB, batch 2    |
| `tinyllava-1b`  | 1.5B   | LLaVA-style, batch 2      |

## Watchdog

Polls every `--poll-interval` seconds. If a run hasn't emitted a `loss` for
`--stall-timeout` seconds, the watchdog:

1. Logs an `interventions` row (reason `stall_recovery`, with old/new batch
   size + attempt counter).
2. Sends SIGTERM (then SIGKILL after a grace period).
3. Relaunches with `batch_size // 2` (clamped at `min_batch_size=1`) as a new
   attempt.
4. Stops trying once the run hits `--max-attempts`.

Tested in `tests/test_watchdog.py` with a fake clock and a deliberately
stalling trainer (`stall_after` config hook).

## Closed Repo, Open Pages

The repo can stay private while GitHub Pages stays public (Pro/Team/Enterprise
plans):

1. **Settings -> Pages -> Build and deployment**: choose "GitHub Actions".
2. **Settings -> Pages -> Visibility**: "Public".
3. The included `.github/workflows/pages.yml` triggers on any push under
   `docs/` and publishes via `actions/deploy-pages`.

## Verdict via Claude

`analyst.py` calls Claude with the comparison table and a JSON summary, asking
for a 4-8 sentence verdict. With no `ANTHROPIC_API_KEY` or no installed
`anthropic` SDK, it falls back to a one-liner naming the lowest-loss variant.

## License

MIT — see [LICENSE](LICENSE).
