"""Data loading, baselines and event-level scoring."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from .structures import SlidingWindow

DATA = Path(__file__).resolve().parents[2] / "data"


def load_nab(name: str) -> Tuple[pd.DataFrame, List[Tuple[int, int]]]:
    """Load a NAB series and its labelled anomaly windows as index ranges."""
    df = pd.read_csv(DATA / "raw" / f"{name}.csv", parse_dates=["timestamp"])
    labels = json.loads((DATA / "raw" / "labels.json").read_text())
    wins = []
    for a, b in labels[f"realKnownCause/{name}.csv"]:
        ia = int(df["timestamp"].searchsorted(pd.Timestamp(a)))
        ib = int(df["timestamp"].searchsorted(pd.Timestamp(b), side="right")) - 1
        wins.append((ia, ib))
    return df, wins


# --------------------------------------------------------------------------
# Baselines (same alert / cool-down rule as the main detector)
# --------------------------------------------------------------------------
def _alerts_from_score(score: np.ndarray, thr, start: int, cooldown: int) -> List[int]:
    thr = np.broadcast_to(thr, score.shape)
    out, last = [], -10**9
    for t in range(start, len(score)):
        if score[t] > thr[t] and t - last >= cooldown:
            out.append(t)
            last = t
    return out


def static_zscore(values: Sequence[float], warmup: int, k: float = 4.0, cooldown: int = 288) -> List[int]:
    """|x - mean| / std from the warm-up period, fixed forever."""
    v = np.asarray(values, float)
    mu, sd = v[:warmup].mean(), v[:warmup].std()
    return _alerts_from_score(np.abs(v - mu) / sd, k, warmup, cooldown)


def rolling_zscore(values: Sequence[float], warmup: int, window: int = 288, k: float = 4.0,
                   cooldown: int = 288) -> List[int]:
    """|x - rolling mean| / rolling std over the previous ``window`` points."""
    w = SlidingWindow(window)
    score = np.zeros(len(values))
    for t, x in enumerate(values):
        if len(w) > 1:
            score[t] = abs(x - w.mean) / (w.std + 1e-9)
        w.push(float(x))
    return _alerts_from_score(score, k, warmup, cooldown)


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
@dataclass
class EventScore:
    n_events: int
    detected: int
    false_alerts: int
    n_alerts: int
    first_hit: List[float]           # fraction of each window elapsed at first alert (nan if missed)

    @property
    def recall(self) -> float:
        return self.detected / self.n_events if self.n_events else float("nan")

    @property
    def precision(self) -> float:
        return (self.n_alerts - self.false_alerts) / self.n_alerts if self.n_alerts else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def score_events(alerts: Sequence[int], windows: Sequence[Tuple[int, int]], start: int = 0) -> EventScore:
    """Event-level scoring in the spirit of NAB.

    An event counts as detected if at least one alert falls inside its window.
    An alert outside every window is a false alert. Only alerts at or after
    ``start`` (the end of warm-up) are counted, and windows that end before
    ``start`` are ignored.
    """
    alerts = [a for a in alerts if a >= start]
    wins = [(a, b) for a, b in windows if b >= start]
    detected, first_hit = 0, []
    in_window = set()
    for a, b in wins:
        hits = [t for t in alerts if a <= t <= b]
        in_window.update(hits)
        if hits:
            detected += 1
            first_hit.append((hits[0] - a) / max(b - a, 1))
        else:
            first_hit.append(float("nan"))
    false_alerts = len([t for t in alerts if t not in in_window])
    return EventScore(len(wins), detected, false_alerts, len(alerts), first_hit)
