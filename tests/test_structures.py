import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from streamad.structures import MonotonicDeque, ReservoirSampler, SlidingWindow  # noqa: E402


@pytest.mark.parametrize("window", [1, 3, 17, 100])
@pytest.mark.parametrize("mode", ["max", "min"])
def test_monotonic_deque_matches_brute_force(window, mode):
    rng = random.Random(window)
    xs = [rng.gauss(0, 1) for _ in range(2000)]
    dq = MonotonicDeque(window, mode)
    f = max if mode == "max" else min
    for i, x in enumerate(xs):
        assert dq.push(x) == f(xs[max(0, i - window + 1): i + 1])


def test_monotonic_deque_handles_ties():
    dq = MonotonicDeque(3, "max")
    assert [dq.push(x) for x in [5, 5, 5, 1, 1, 1]] == [5, 5, 5, 5, 5, 1]


def test_sliding_window_stats():
    rng = np.random.default_rng(0)
    xs = rng.normal(50, 5, 1000)
    w = SlidingWindow(37)
    for i, x in enumerate(xs):
        w.push(float(x))
        ref = xs[max(0, i - 36): i + 1]
        assert w.mean == pytest.approx(ref.mean())
        assert w.std == pytest.approx(ref.std(), abs=1e-6)
        assert w.max == ref.max() and w.min == ref.min()
        assert w.first == ref[0] and w.last == ref[-1]


def test_reservoir_size_and_membership():
    r = ReservoirSampler(50, seed=1)
    r.extend(range(10_000))
    assert len(r) == 50 and r.n_seen == 10_000
    assert sorted(r.items()) == sorted(r.indices())


def test_reservoir_is_uniform():
    # every one of n items should be kept with probability k / n
    n, k, runs = 200, 20, 4000
    counts = np.zeros(n)
    for s in range(runs):
        r = ReservoirSampler(k, seed=s)
        r.extend(range(n))
        counts[r.items()] += 1
    freq = counts / runs
    assert np.allclose(freq, k / n, atol=0.03)
    # first half and second half should be equally represented
    assert abs(freq[: n // 2].mean() - freq[n // 2:].mean()) < 0.005


def test_reservoir_decay_prefers_recent_items():
    r = ReservoirSampler(100, decay=1e-3, seed=0)
    r.extend(range(20_000))
    assert np.median(r.items()) > 15_000
