"""Unit tests for the pure rendering/formatting helpers in orchestrator.analyst.

These cover the table renderers and plotting helper that were de-duplicated in
the refactor. They are dependency-light: matplotlib (already a project dep) is
imported via the module, but no DB, network, or Anthropic SDK is touched.
"""

from __future__ import annotations

import pytest

analyst = pytest.importorskip("orchestrator.analyst")
RunSummary = analyst.RunSummary


def _summary(**overrides):
    base = dict(
        name="v1",
        attempts=1,
        final_loss=1.2345678,
        best_loss=0.9,
        final_accuracy=0.5,
        best_accuracy=0.6,
        steps_completed=100,
        status="done",
        interventions=0,
    )
    base.update(overrides)
    return RunSummary(**base)


# ---------- formatting ----------

def test_fmt_cell_none_is_em_dash():
    assert analyst._fmt_cell(None) == "—"


def test_fmt_cell_float_is_four_decimals():
    assert analyst._fmt_cell(1.2345678) == "1.2346"
    assert analyst._fmt_cell(0.9) == "0.9000"


def test_fmt_cell_passes_through_int_and_str():
    assert analyst._fmt_cell(7) == "7"
    assert analyst._fmt_cell("done") == "done"


def test_fmt_cell_html_escapes_strings_but_not_numbers():
    assert analyst._fmt_cell_html("a<b>&") == "a&lt;b&gt;&amp;"
    assert analyst._fmt_cell_html(0.9) == "0.9000"
    assert analyst._fmt_cell_html(None) == "—"


# ---------- shared column order ----------

def test_row_cells_match_header_count():
    # Regression guard for the de-dup: renderers must stay in lock-step.
    assert len(analyst._row_cells(_summary())) == len(analyst._TABLE_HEADERS)


def test_row_cells_order():
    s = _summary(name="alpha", status="failed", attempts=3, interventions=2,
                 steps_completed=42, best_loss=0.1, final_loss=0.2,
                 best_accuracy=0.7, final_accuracy=0.65)
    assert analyst._row_cells(s) == [
        "alpha", "failed", 3, 2, 42, 0.1, 0.2, 0.7, 0.65,
    ]


# ---------- markdown table ----------

def test_markdown_table_header_and_separator():
    out = analyst._markdown_table([])
    lines = out.splitlines()
    assert lines[0] == "| " + " | ".join(analyst._TABLE_HEADERS) + " |"
    # separator has one '---' per column
    assert lines[1].count("---") == len(analyst._TABLE_HEADERS)


def test_markdown_table_row_formats_floats_and_none():
    s = _summary(best_loss=None, final_loss=1.23456)
    out = analyst._markdown_table([s])
    row = out.splitlines()[-1]
    assert "1.2346" in row          # float rounded to 4dp
    assert "—" in row               # None rendered as em dash


# ---------- html table ----------

def test_html_table_has_one_row_per_summary():
    rows = [_summary(name="a"), _summary(name="b")]
    html_out = analyst._markdown_table_to_html(rows)
    assert html_out.count("<tr>") == 1 + len(rows)  # header row + data rows
    assert html_out.startswith("<table>")


def test_html_table_escapes_variant_name():
    s = _summary(name="<script>")
    html_out = analyst._markdown_table_to_html([s])
    assert "&lt;script&gt;" in html_out
    assert "<script>" not in html_out


# ---------- plotting helper (smoke) ----------

def test_save_metric_plot_writes_file(tmp_path):
    series = {"v1": [{"step": 1, "loss": 2.0, "accuracy": 0.3},
                     {"step": 2, "loss": 1.5, "accuracy": 0.4},
                     {"step": 2, "loss": None, "accuracy": None}]}  # terminal row
    out = tmp_path / "loss.png"
    analyst._save_metric_plot(series, "loss", "Loss", "Training loss", out)
    assert out.exists() and out.stat().st_size > 0


def test_save_plots_writes_both_pngs(tmp_path):
    series = {"v1": [{"step": 1, "loss": 2.0, "accuracy": 0.3}]}
    analyst._save_plots(series, tmp_path)
    assert (tmp_path / "loss.png").exists()
    assert (tmp_path / "accuracy.png").exists()
