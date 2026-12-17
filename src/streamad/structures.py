"""Streaming data structures.

Everything here processes one observation at a time and keeps bounded memory,
so it works on an unbounded stream.

* ``MonotonicDeque``     - sliding-window max or min in amortised O(1) per update.
* ``SlidingWindow``      - fixed-size window with O(1) mean / variance and
                           O(1) amortised min / max (two monotonic deques).
* ``ReservoirSampler``   - min-heap based reservoir sampling (Efraimidis-Spirakis
                           A-Res). Uniform by default, optionally recency-weighted.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque
from typing import Any, Generic, Iterable, List, Optional, TypeVar

T = TypeVar("T")


class MonotonicDeque:
    """Maximum (or minimum) of the last ``window`` values.

    The deque stores ``(index, value)`` pairs whose values are monotonically
    decreasing (for max). A new value pops every smaller value from the back,
    because those can never be the maximum again while the new value is in the
    window. The front is dropped once it falls out of the window. Every element
    is pushed and popped at most once, so the cost is amortised O(1) per update
    and O(window) memory in the worst case.
    """

    def __init__(self, window: int, mode: str = "max") -> None:
        if window < 1:
            raise ValueError("window must be >= 1")
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.window = window
        self._sign = 1.0 if mode == "max" else -1.0
        self._dq: deque[tuple[int, float]] = deque()
        self._i = -1

    def push(self, x: float) -> float:
        """Add ``x`` and return the current window extreme."""
        self._i += 1
        v = self._sign * x
        dq = self._dq
        while dq and dq[-1][1] <= v:
            dq.pop()
        dq.append((self._i, v))
        if dq[0][0] <= self._i - self.window:
            dq.popleft()
        return self._sign * dq[0][1]

    @property
    def value(self) -> float:
        if not self._dq:
            raise ValueError("empty")
        return self._sign * self._dq[0][1]


class SlidingWindow:
    """Fixed-size window with constant-time summary statistics.

    mean / std use running sums (O(1)); min / max use two monotonic deques
    (amortised O(1)). ``first`` and ``last`` give the slope over the window.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._buf: deque[float] = deque()
        self._sum = 0.0
        self._sumsq = 0.0
        self._max = MonotonicDeque(size, "max")
        self._min = MonotonicDeque(size, "min")

    def push(self, x: float) -> None:
        self._buf.append(x)
        self._sum += x
        self._sumsq += x * x
        if len(self._buf) > self.size:
            old = self._buf.popleft()
            self._sum -= old
            self._sumsq -= old * old
        self._max.push(x)
        self._min.push(x)

    def __len__(self) -> int:
        return len(self._buf)

    @property
    def full(self) -> bool:
        return len(self._buf) == self.size

    @property
    def mean(self) -> float:
        return self._sum / len(self._buf)

    @property
    def std(self) -> float:
        n = len(self._buf)
        var = max(self._sumsq / n - (self._sum / n) ** 2, 0.0)
        return math.sqrt(var)

    @property
    def max(self) -> float:
        return self._max.value

    @property
    def min(self) -> float:
        return self._min.value

    @property
    def first(self) -> float:
        return self._buf[0]

    @property
    def last(self) -> float:
        return self._buf[-1]


class ReservoirSampler(Generic[T]):
    """Keep a sample of ``k`` items from a stream of unknown length.

    Each item gets the key ``u ** (1 / w)`` with ``u ~ Uniform(0, 1)`` and
    weight ``w``. The reservoir is the ``k`` items with the largest keys,
    held in a min-heap so the weakest key sits at the root: a new item only
    has to beat ``heap[0]``, which costs O(log k) when it does and O(1) when it
    doesn't. With ``w = 1`` this is an exactly uniform sample (every item seen
    so far is in the reservoir with probability k/n).

    ``decay > 0`` gives item ``t`` the weight ``exp(decay * t)``, which biases
    the sample toward recent data so it can follow slow drift. Keys are kept in
    log space so the weights never overflow.
    """

    def __init__(self, k: int, decay: float = 0.0, seed: Optional[int] = None) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.k = k
        self.decay = decay
        self._rng = random.Random(seed)
        self._heap: List[tuple[float, int, Any]] = []
        self.n_seen = 0

    def push(self, item: T) -> bool:
        """Offer ``item``; return True if it entered the reservoir."""
        t = self.n_seen
        self.n_seen += 1
        u = self._rng.random() or 1e-300
        # log(u ** (1/w)) = log(u) / w, with w = exp(decay * t)
        log_key = math.log(u) * math.exp(-self.decay * t)
        entry = (log_key, t, item)
        if len(self._heap) < self.k:
            heapq.heappush(self._heap, entry)
            return True
        if log_key > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)
            return True
        return False

    def extend(self, items: Iterable[T]) -> None:
        for it in items:
            self.push(it)

    def items(self) -> List[T]:
        return [e[2] for e in self._heap]

    def indices(self) -> List[int]:
        return [e[1] for e in self._heap]

    def __len__(self) -> int:
        return len(self._heap)
