#!/usr/bin/env python3
"""Stub multimodal trainer.

Real training of even small VLMs (SmolVLM-256M, moondream2, TinyLLaVA-1.5B) on
a laptop takes hours-to-days and isn't useful for exercising the orchestrator.
This script simulates a training curve so the orchestrator can be tested
end-to-end without GPUs.

Replace the body of `train()` with a real training loop when you're ready —
the orchestrator only requires that you keep emitting one JSON object per line
on stdout, with at minimum a `step` field, plus optional `loss` / `accuracy`.

Hardware detection follows the project's CUDA / MPS / CPU convention.

CLI:
    python3 -u multimodal_train.py '<json-config>'

Config keys:
    name           variant label
    model          HF id (informational)
    steps          total steps to run         (default 200)
    batch_size     per-device batch size      (default 4)
    lr             learning rate              (default 1e-4)
    seed           rng seed                   (default 0)
    log_every      emit metrics every N steps (default 1)
    step_seconds   wallclock per step         (default 0.05)
    stall_after    stop emitting metrics after this step (test hook; default null)
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from typing import Any


def detect_device() -> str:
    """CUDA -> MPS -> CPU. Match the global Python project convention."""
    try:
        import torch  # noqa: F401
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except ImportError:
        return "cpu"


def _emit(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def train(config: dict[str, Any]) -> int:
    name = config.get("name", "unnamed")
    steps = int(config.get("steps", 200))
    batch_size = int(config.get("batch_size", 4))
    lr = float(config.get("lr", 1.0e-4))
    seed = int(config.get("seed", 0))
    log_every = int(config.get("log_every", 1))
    step_seconds = float(config.get("step_seconds", 0.05))
    stall_after = config.get("stall_after")  # None or int

    device = detect_device()
    rng = random.Random(seed)
    seq_len = int(config.get("seq_len", 1024))  # tokens per sample (informational)

    _emit({
        "step": 0,
        "event": "start",
        "name": name,
        "model": config.get("model"),
        "device": device,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "seq_len": seq_len,
    })

    base_decay = 0.018 * (4.0 / max(batch_size, 1)) ** 0.25
    noise_scale = 0.06 * (4.0 / max(batch_size, 1)) ** 0.5
    LN2 = math.log(2.0)

    for step in range(1, steps + 1):
        t0 = time.time()
        time.sleep(step_seconds)
        wall = time.time() - t0

        if stall_after is not None and step > int(stall_after):
            time.sleep(1.0)
            continue

        loss = 0.5 + 3.0 * math.exp(-base_decay * step) + rng.uniform(-noise_scale, noise_scale)
        # Validation loss: tracks train loss with a small generalization gap that
        # grows over steps — the canonical overfitting signature.
        val_gap = 0.02 + 0.0008 * step + rng.uniform(-0.01, 0.01)
        val_loss = loss + max(0.0, val_gap)
        accuracy = max(0.0, min(1.0, 0.2 + (1.0 - math.exp(-base_decay * step)) * 0.7
                                + rng.uniform(-0.02, 0.02)))
        # Traditional LLM metrics
        perplexity = math.exp(loss)
        val_perplexity = math.exp(val_loss)
        bits_per_token = loss / LN2
        tokens_per_sec = (batch_size * seq_len) / max(wall, 1e-6)
        # Gradient norm: starts large, decays, noisy
        grad_norm = 4.0 * math.exp(-0.012 * step) + 0.3 + rng.uniform(-0.05, 0.05)

        if step % log_every == 0 or step == steps:
            _emit({
                "step": step,
                "loss": round(loss, 4),
                "accuracy": round(accuracy, 4),
                "perplexity": round(perplexity, 4),
                "val_loss": round(val_loss, 4),
                "val_perplexity": round(val_perplexity, 4),
                "bits_per_token": round(bits_per_token, 4),
                "tokens_per_sec": round(tokens_per_sec, 1),
                "grad_norm": round(grad_norm, 4),
            })

    _emit({"step": steps, "event": "end", "name": name})
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: multimodal_train.py '<json-config>'\n")
        return 2
    try:
        config = json.loads(sys.argv[1])
    except json.JSONDecodeError as e:
        sys.stderr.write(f"invalid config json: {e}\n")
        return 2
    return train(config)


if __name__ == "__main__":
    sys.exit(main())
