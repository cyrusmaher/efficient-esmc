from __future__ import annotations

import math


def lr_multiplier(
    position: int | float,
    warmup: int | float,
    total: int | float,
    *,
    min_frac: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.1,
) -> float:
    """Return warmup + decay LR multiplier.

    ``cosine`` decays immediately after warmup. ``wsd`` holds the peak LR until the
    final ``decay_frac`` of the run, then uses the same cosine cooldown.
    """
    if not math.isfinite(float(min_frac)) or min_frac < 0 or min_frac > 1:
        raise ValueError("min_frac must be in [0, 1]")
    if not math.isfinite(float(decay_frac)) or decay_frac <= 0 or decay_frac > 1:
        raise ValueError("decay_frac must be in (0, 1]")
    if schedule not in {"cosine", "wsd"}:
        raise ValueError(f"unknown LR schedule {schedule!r}")
    if warmup <= 0:
        warmup = 0
    if total <= warmup:
        total = warmup + 1
    if position < warmup:
        return (float(position) + 1.0) / max(float(warmup), 1.0)

    if schedule == "wsd":
        decay_span = max((float(total) - float(warmup)) * float(decay_frac), 1.0)
        decay_start = float(total) - decay_span
        if position < decay_start:
            return 1.0
        prog = (float(position) - decay_start) / decay_span
    else:
        prog = (float(position) - float(warmup)) / max(float(total) - float(warmup), 1.0)

    prog = min(max(prog, 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_frac) + (1.0 - float(min_frac)) * cos


def lr_at(
    position: int | float,
    peak_lr: float,
    warmup: int | float,
    total: int | float,
    *,
    min_frac: float = 0.1,
    schedule: str = "cosine",
    decay_frac: float = 0.1,
) -> float:
    return float(peak_lr) * lr_multiplier(
        position,
        warmup,
        total,
        min_frac=min_frac,
        schedule=schedule,
        decay_frac=decay_frac,
    )
