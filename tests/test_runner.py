"""Unit tests for the pure helpers in orchestrator.runner.

`_try_parse_metric` is the contract between trainers and the orchestrator:
trainers emit one JSON object per stdout line, and only dicts carrying a
"step" key count as metrics. Everything else is free-form log output.
These tests pin that contract. Dependency-light: stdlib only.
"""

from __future__ import annotations

import json
import sys

import pytest

runner = pytest.importorskip("orchestrator.runner")


# ---------- _try_parse_metric ----------

def test_parses_valid_metric_line():
    assert runner._try_parse_metric('{"step": 12, "loss": 1.42}') == {
        "step": 12, "loss": 1.42,
    }


def test_strips_surrounding_whitespace():
    assert runner._try_parse_metric('   {"step": 1}  ') == {"step": 1}


def test_rejects_non_json_log_line():
    assert runner._try_parse_metric("loading checkpoint...") is None


def test_rejects_blank_line():
    assert runner._try_parse_metric("") is None
    assert runner._try_parse_metric("   ") is None


def test_rejects_json_without_step_key():
    # A dict that doesn't carry a step is not a metric row.
    assert runner._try_parse_metric('{"loss": 1.0}') is None


def test_rejects_non_dict_json():
    # A bare JSON list/number isn't a metric, even though it parses.
    assert runner._try_parse_metric("[1, 2, 3]") is None


def test_rejects_line_not_starting_with_brace():
    # Fast-path guard: anything not starting with '{' is treated as a log.
    assert runner._try_parse_metric('"step": 1') is None


# ---------- _build_cmd ----------

def test_build_cmd_uses_unbuffered_python_and_json_config():
    cmd = runner._build_cmd("trainers/x.py", {"name": "v1", "steps": 3})
    assert cmd[0] == sys.executable
    assert cmd[1] == "-u"
    assert cmd[2] == "trainers/x.py"
    # The config is passed as a single JSON argument that round-trips.
    assert json.loads(cmd[3]) == {"name": "v1", "steps": 3}
