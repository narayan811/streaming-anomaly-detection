import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from streamad.autoencoder import Autoencoder  # noqa: E402
from streamad.detector import DetectorConfig, StreamingDetector  # noqa: E402
from streamad.evaluate import score_events  # noqa: E402
from streamad.synthetic import make_stream  # noqa: E402


def test_autoencoder_learns_low_rank_data():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(1000, 2))
    X = z @ rng.normal(size=(2, 6)) + 0.01 * rng.normal(size=(1000, 6))
    ae = Autoencoder(6, hidden=12, bottleneck=2)
    losses = ae.fit(X, epochs=80)
    assert losses[-1] < 0.2 * losses[0]
    off = X[:5] + 5.0 * rng.normal(size=(5, 6))
    assert ae.score(off).mean() > 10 * ae.score(X).mean()


def test_detector_finds_injected_anomalies():
    st = make_stream(n=8000, n_anomalies=5, warmup=2016, seed=42)
    cfg = DetectorConfig(warmup=2016)
    trace = StreamingDetector(cfg).run(st.values)
    res = score_events(trace.alerts, st.windows, cfg.warmup)
    assert res.recall >= 0.8
    assert len(trace.score) == len(st.values)
