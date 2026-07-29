"""Post-run analysis: plots, comparison table, written verdict.

The verdict is produced by Claude via the Anthropic SDK. Everything else is
local matplotlib + jinja-free string templating.

Output layout (everything goes under <out_dir>):
    <out_dir>/index.html
    <out_dir>/comparison.md
    <out_dir>/loss.png
    <out_dir>/accuracy.png
    <out_dir>/runs.json     # raw data for the dashboard
"""

from __future__ import annotations

import html
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import db  # noqa: E402

log = logging.getLogger("orchestrator.analyst")


# ---------- data assembly ----------

@dataclass
class RunSummary:
    name: str
    attempts: int
    final_loss: float | None
    best_loss: float | None
    final_accuracy: float | None
    best_accuracy: float | None
    steps_completed: int
    status: str
    interventions: int


def _summarize(conn) -> tuple[list[RunSummary], dict[str, list[dict]]]:
    """Aggregate one row per variant name (across attempts), plus per-name metric series.

    For metrics we only show the *last attempt* — that's the one that actually
    converged after any watchdog interventions.
    """
    summaries: list[RunSummary] = []
    series: dict[str, list[dict]] = {}

    runs = db.all_runs(conn)
    by_name: dict[str, list] = {}
    for r in runs:
        by_name.setdefault(r["name"], []).append(r)

    for name, rows in by_name.items():
        rows = sorted(rows, key=lambda r: r["attempt"])
        last = rows[-1]
        last_attempt = last["attempt"]
        metrics = db.metrics_for_run(conn, last["id"])

        # The trainer's terminal "end" row has step but no loss — skip those
        # so final_* reflects the last training step that actually emitted a value.
        last_loss_row = next((m for m in reversed(metrics) if m["loss"] is not None), None)
        last_acc_row = next((m for m in reversed(metrics) if m["accuracy"] is not None), None)

        # Aggregate stats across all attempts for the variant.
        all_losses = []
        all_accs = []
        steps = 0
        for r in rows:
            for m in db.metrics_for_run(conn, r["id"]):
                if m["loss"] is not None:
                    all_losses.append(m["loss"])
                if m["accuracy"] is not None:
                    all_accs.append(m["accuracy"])
                steps = max(steps, m["step"])

        intervention_count = 0
        for r in rows:
            intervention_count += len(db.interventions_for_run(conn, r["id"]))

        summaries.append(
            RunSummary(
                name=name,
                attempts=last_attempt,
                final_loss=last_loss_row["loss"] if last_loss_row else None,
                best_loss=min(all_losses) if all_losses else None,
                final_accuracy=last_acc_row["accuracy"] if last_acc_row else None,
                best_accuracy=max(all_accs) if all_accs else None,
                steps_completed=steps,
                status=last["status"],
                interventions=intervention_count,
            )
        )
        series[name] = [
            {"step": m["step"], "loss": m["loss"], "accuracy": m["accuracy"]}
            for m in metrics
        ]

    summaries.sort(key=lambda s: (s.best_loss if s.best_loss is not None else float("inf")))
    return summaries, series


# ---------- plots ----------

def _save_metric_plot(
    series: dict[str, list[dict]],
    metric: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot one per-variant metric series (e.g. "loss" or "accuracy").

    Only points where the metric is present are plotted, so the terminal
    "end" row (step but no loss/accuracy) is skipped automatically.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for name, points in series.items():
        xs = [p["step"] for p in points if p[metric] is not None]
        ys = [p[metric] for p in points if p[metric] is not None]
        if xs:
            ax.plot(xs, ys, label=name, linewidth=1.5)
            plotted = True
    ax.set_xlabel("Step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if plotted:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _save_plots(series: dict[str, list[dict]], out_dir: Path) -> None:
    _save_metric_plot(series, "loss", "Loss", "Training loss per variant",
                      out_dir / "loss.png")
    _save_metric_plot(series, "accuracy", "Accuracy", "Validation accuracy per variant",
                      out_dir / "accuracy.png")


# ---------- comparison table ----------

# Column order is shared by the markdown and HTML renderers below; keep
# _TABLE_HEADERS and _row_cells() in lock-step so the two tables never diverge.
_TABLE_HEADERS = [
    "variant", "status", "attempts", "interventions",
    "steps", "best_loss", "final_loss", "best_acc", "final_acc",
]


def _row_cells(s: RunSummary) -> list:
    """Per-row cell values in the same order as _TABLE_HEADERS."""
    return [
        s.name, s.status, s.attempts, s.interventions,
        s.steps_completed, s.best_loss, s.final_loss,
        s.best_accuracy, s.final_accuracy,
    ]


def _fmt_cell(v) -> str:
    """Render a cell value: floats to 4dp, None as an em dash, else str()."""
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _markdown_table(summaries: list[RunSummary]) -> str:
    lines = ["| " + " | ".join(_TABLE_HEADERS) + " |",
             "|" + "|".join(["---"] * len(_TABLE_HEADERS)) + "|"]
    for s in summaries:
        lines.append("| " + " | ".join(_fmt_cell(x) for x in _row_cells(s)) + " |")
    return "\n".join(lines)


# ---------- verdict via Claude ----------

def _call_claude_for_verdict(table_md: str, summaries: list[RunSummary]) -> str:
    """Ask Claude which variant won and why. Falls back to a deterministic
    blurb if ANTHROPIC_API_KEY isn't set or the SDK isn't installed."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        log.warning("ANTHROPIC_API_KEY not set — using fallback verdict")
        return _fallback_verdict(summaries)

    try:
        import anthropic
    except ImportError:
        log.warning("anthropic SDK not installed — using fallback verdict")
        return _fallback_verdict(summaries)

    client = anthropic.Anthropic(api_key=api_key)
    summary_payload = [
        {
            "name": s.name, "status": s.status, "attempts": s.attempts,
            "interventions": s.interventions, "steps_completed": s.steps_completed,
            "best_loss": s.best_loss, "final_loss": s.final_loss,
            "best_accuracy": s.best_accuracy, "final_accuracy": s.final_accuracy,
        }
        for s in summaries
    ]

    user_text = (
        "You are reviewing results from a parallel multimodal-LLM training sweep "
        "intended to identify the strongest small (laptop-fittable) variant. "
        "Here is the comparison table:\n\n"
        f"{table_md}\n\n"
        "Raw summary as JSON:\n"
        f"{json.dumps(summary_payload, indent=2)}\n\n"
        "Write a concise verdict (4-8 sentences). Pick a winner. Justify the choice "
        "using the metrics. Note any caveats — runs that needed watchdog interventions, "
        "runs that didn't converge, or near-ties. Return plain prose, no bullet lists, "
        "no preamble like 'Here is the verdict'."
    )

    try:
        response = client.messages.create(
            model="claude-opus-4-7",
            max_tokens=1024,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": user_text}],
        )
    except Exception as e:
        log.warning("Claude API call failed: %s — using fallback verdict", e)
        return _fallback_verdict(summaries)

    parts = [b.text for b in response.content if getattr(b, "type", None) == "text"]
    return "\n".join(parts).strip() or _fallback_verdict(summaries)


def _fallback_verdict(summaries: list[RunSummary]) -> str:
    if not summaries:
        return "No runs completed; no verdict available."
    winner = summaries[0]  # already sorted by best_loss
    msg = (
        f"{winner.name} is the strongest variant with best_loss={winner.best_loss} "
        f"after {winner.steps_completed} steps."
    )
    if winner.interventions > 0:
        msg += f" Note: {winner.interventions} watchdog intervention(s) — confirm stability."
    return msg


# ---------- HTML dashboard ----------

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Multimodal sweep results</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
    h1, h2 {{ font-weight: 600; }}
    table {{ border-collapse: collapse; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ddd; padding: 6px 10px; text-align: right; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ background: #f6f6f6; }}
    img {{ max-width: 100%; }}
    .verdict {{ background: #f9f5e7; padding: 1rem 1.25rem; border-left: 3px solid #c79f00;
                border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Multimodal sweep results</h1>
  <p><em>Generated by the parallel training orchestrator.</em></p>

  <h2>Verdict</h2>
  <div class="verdict">{verdict_html}</div>

  <h2>Comparison</h2>
  {table_html}

  <h2>Loss</h2>
  <img src="loss.png" alt="loss curves">

  <h2>Accuracy</h2>
  <img src="accuracy.png" alt="accuracy curves">
</body>
</html>
"""


def _fmt_cell_html(v) -> str:
    """Like _fmt_cell but HTML-escapes string values (floats/None are safe)."""
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.4f}"
    return html.escape(str(v))


def _markdown_table_to_html(summaries: list[RunSummary]) -> str:
    head = "<thead><tr>" + "".join(f"<th>{h}</th>" for h in _TABLE_HEADERS) + "</tr></thead>"
    rows = []
    for s in summaries:
        cells = "".join(f"<td>{_fmt_cell_html(x)}</td>" for x in _row_cells(s))
        rows.append("<tr>" + cells + "</tr>")
    return f"<table>{head}<tbody>{''.join(rows)}</tbody></table>"


# ---------- public entrypoint ----------

def analyze(db_path: str | Path, out_dir: str | Path = "docs") -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    conn = db.connect(db_path)
    try:
        summaries, series = _summarize(conn)
    finally:
        conn.close()

    _save_plots(series, out_dir)
    table_md = _markdown_table(summaries)
    verdict = _call_claude_for_verdict(table_md, summaries)

    (out_dir / "comparison.md").write_text(
        f"# Multimodal sweep comparison\n\n## Verdict\n\n{verdict}\n\n## Results\n\n{table_md}\n"
    )
    (out_dir / "runs.json").write_text(json.dumps({
        "summaries": [s.__dict__ for s in summaries],
        "series": series,
    }, indent=2))

    table_html = _markdown_table_to_html(summaries)
    verdict_html = html.escape(verdict).replace("\n", "<br>")
    (out_dir / "index.html").write_text(_HTML_TEMPLATE.format(
        table_html=table_html, verdict_html=verdict_html,
    ))

    log.info("analysis written to %s", out_dir)
    return {"summaries": summaries, "verdict": verdict, "out_dir": str(out_dir)}
