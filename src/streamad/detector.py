"""Online anomaly detector: windowed features -> autoencoder score -> adaptive threshold.

One call to ``StreamingDetector.update(x)`` per observation:

1. Push ``x`` into a short and a long ``SlidingWindow`` (O(1) stats via running
   sums and monotonic deques).
2. Turn the windows into a feature vector (level, deviation, spread, range,
   slope).
3. During warm-up, only collect feature vectors in a reservoir. At the end of
   warm-up, train the autoencoder on that reservoir.
4. After warm-up, score the vector by reconstruction error, smooth the score
   over a few steps, and compare it with a robust threshold (median + k*MAD of
   log scores) computed from a reservoir sample of past scores. Raise an alert when it crosses, then stay
   quiet for a cool-down period.
5. Feature vectors that look normal go into the feature reservoir, and the
   autoencoder is periodically refreshed on it so the model follows drift
   without storing the whole stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .autoencoder import Autoencoder
from .structures import ReservoirSampler, SlidingWindow

FEATURE_NAMES = [
    "value",
    "long_mean",
    "value_minus_long_mean",
    "short_mean_minus_long_mean",
    "log_short_std",
    "long_std",
    "short_range",
    "long_max_minus_value",
    "value_minus_long_min",
    "short_slope",
]


@dataclass
class DetectorConfig:
    short_window: int = 12           # 1 hour of 5-minute readings
    long_window: int = 288           # 1 day of 5-minute readings
    warmup: int = 2000               # observations used only for training
    feature_reservoir: int = 2000
    score_reservoir: int = 3000
    score_decay: float = 2e-4        # recency bias of the score reservoir
    calibration: int = 288           # steps scored before the first alert is allowed
    reservoir_decay: float = 2e-4    # recency bias of the feature reservoir
    log_scores: bool = True
    mad_k: float = 3.5               # threshold = median + k * MAD of log scores
    smooth: int = 6                  # score smoothing window
    cooldown: int = 288              # min steps between alerts
    retrain_every: int = 2016        # refresh the model weekly (0 disables)
    retrain_epochs: int = 15
    threshold_every: int = 50        # recompute the quantile every N steps
    hidden: int = 16
    bottleneck: int = 3
    epochs: int = 60
    seed: int = 7


@dataclass
class DetectorTrace:
    score: List[float] = field(default_factory=list)
    threshold: List[float] = field(default_factory=list)
    alerts: List[int] = field(default_factory=list)


class StreamingDetector:
    def __init__(self, cfg: Optional[DetectorConfig] = None) -> None:
        self.cfg = cfg or DetectorConfig()
        c = self.cfg
        self.short = SlidingWindow(c.short_window)
        self.long = SlidingWindow(c.long_window)
        self.feat_res: ReservoirSampler = ReservoirSampler(c.feature_reservoir, decay=c.reservoir_decay, seed=c.seed)
        self.score_res: ReservoirSampler = ReservoirSampler(c.score_reservoir, decay=c.score_decay, seed=c.seed + 1)
        self.smooth = SlidingWindow(c.smooth)
        self.model = Autoencoder(len(FEATURE_NAMES), c.hidden, c.bottleneck, seed=c.seed)
        self.t = -1
        self.trained = False
        self.threshold = np.inf
        self.last_alert = -10**9
        self.trace = DetectorTrace()
        self.n_retrains = 0
        self.t_live = 0

    def features(self) -> np.ndarray:
        s, l = self.short, self.long
        x = s.last
        return np.array([
            x,
            l.mean,
            x - l.mean,
            s.mean - l.mean,
            np.log(s.std + 1e-3),
            l.std,
            s.max - s.min,
            l.max - x,
            x - l.min,
            s.last - s.first,
        ])

    def update(self, x: float) -> Optional[bool]:
        """Process one observation. Returns None during warm-up, else whether it alerted."""
        c = self.cfg
        self.t += 1
        self.short.push(x)
        self.long.push(x)
        f = self.features()

        if self.t < c.warmup:
            if self.t >= c.short_window:
                self.feat_res.push(f)
            self.trace.score.append(np.nan)
            self.trace.threshold.append(np.nan)
            return None

        if not self.trained:
            self.model.fit(np.array(self.feat_res.items()), epochs=c.epochs)
            self.trained = True
            self.t_live = self.t

        raw = float(self.model.score(f)[0])
        self.smooth.push(raw)
        s = self.smooth.mean
        live = self.t - self.t_live
        if live < c.calibration:
            # Calibration: score unseen data first (in-sample training errors are
            # too optimistic to set a threshold), no alerts yet.
            self.score_res.push(raw)
            if live == c.calibration - 1:
                self._refresh_threshold()
            self.trace.score.append(s)
            self.trace.threshold.append(np.nan)
            return False
        if raw <= self.threshold:
            self.score_res.push(raw)         # keep anomalies out of the threshold estimate
        if live % c.threshold_every == 0:
            self._refresh_threshold()

        alert = s > self.threshold and self.t - self.last_alert >= c.cooldown
        if alert:
            self.last_alert = self.t
            self.trace.alerts.append(self.t)
        if raw <= self.threshold:
            self.feat_res.push(f)            # ...and out of the training sample

        if c.retrain_every and (self.t - c.warmup) > 0 and (self.t - c.warmup) % c.retrain_every == 0:
            self.model.fit(np.array(self.feat_res.items()), epochs=c.retrain_epochs, refit_scaler=False)
            self.n_retrains += 1

        self.trace.score.append(s)
        self.trace.threshold.append(self.threshold)
        return alert

    def _refresh_threshold(self) -> None:
        # Robust threshold on log scores: median + k * 1.4826 * MAD. A plain high
        # quantile breaks down once real anomalies make up a few percent of the
        # score reservoir; the median and MAD tolerate that contamination.
        x = np.asarray(self.score_res.items())
        if self.cfg.log_scores:
            x = np.log(x + 1e-12)
        med = np.median(x)
        mad = 1.4826 * np.median(np.abs(x - med))
        thr = med + self.cfg.mad_k * mad
        self.threshold = float(np.exp(thr) if self.cfg.log_scores else thr)

    def run(self, values) -> DetectorTrace:
        for v in values:
            self.update(float(v))
        return self.trace
