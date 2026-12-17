"""Simulated sensor stream with injected, labelled anomalies.

The stream mimics a 5-minute temperature sensor: a daily cycle, AR(1) noise
and slow upward drift. Five kinds of fault are injected at random times after
warm-up, so the exact ground truth is known:

* spike       - a few readings far from the normal level
* level_shift - the level drops abruptly for a couple of hours
* noise_burst - the variance jumps (loose connection, vibration)
* stuck       - the sensor freezes at one value
* ramp        - a steady slide away from normal (slow failure)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

KINDS = ["spike", "level_shift", "noise_burst", "stuck", "ramp"]


@dataclass
class SyntheticStream:
    values: np.ndarray
    windows: List[Tuple[int, int]]       # labelled anomaly windows (inclusive)
    kinds: List[str]


def make_stream(n: int = 17280, n_anomalies: int = 15, warmup: int = 2016,
                period: int = 288, seed: int = 0, tolerance: int = 36) -> SyntheticStream:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    noise = np.zeros(n)
    eps = rng.normal(0, 0.6, n)
    for i in range(1, n):
        noise[i] = 0.8 * noise[i - 1] + eps[i]
    x = 80 + 5 * np.sin(2 * np.pi * t / period) + 4 * t / n + noise

    # spread anomalies evenly after warm-up, with jitter, so they never overlap
    slots = np.linspace(warmup + 300, n - 300, n_anomalies).astype(int)
    windows, kinds = [], []
    for k, s in enumerate(slots):
        s = int(s + rng.integers(-100, 100))
        kind = KINDS[k % len(KINDS)]
        if kind == "spike":
            L = int(rng.integers(2, 5))
            x[s:s + L] += rng.choice([-1, 1]) * rng.uniform(10, 15)
        elif kind == "level_shift":
            L = int(rng.integers(18, 36))
            x[s:s + L] -= rng.uniform(8, 12)
        elif kind == "noise_burst":
            L = int(rng.integers(24, 48))
            x[s:s + L] += rng.normal(0, 3.0, L)
        elif kind == "stuck":
            L = int(rng.integers(36, 72))
            x[s:s + L] = x[s]
        else:  # ramp
            L = int(rng.integers(48, 96))
            x[s:s + L] -= np.linspace(0, rng.uniform(12, 18), L)
        windows.append((s, s + L - 1 + tolerance))
        kinds.append(kind)
    return SyntheticStream(x, windows, kinds)
