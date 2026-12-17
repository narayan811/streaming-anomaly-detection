"""A small dense autoencoder written in NumPy (no deep-learning framework).

Architecture: d -> h -> b -> h -> d with tanh hidden layers and a linear
output, trained with Adam on mean squared error. With d = 8 features this is a
few hundred parameters, so scoring one window is a handful of tiny matrix
products and retraining on a 2,000-sample reservoir takes well under a second.
"""
from __future__ import annotations

import numpy as np


class Autoencoder:
    def __init__(self, n_in: int, hidden: int = 16, bottleneck: int = 3, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        sizes = [n_in, hidden, bottleneck, hidden, n_in]
        self.W = [rng.normal(0, np.sqrt(1.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0
        self.mu = np.zeros(n_in)
        self.sd = np.ones(n_in)
        self.rng = rng

    @property
    def n_params(self) -> int:
        return int(sum(w.size for w in self.W) + sum(b.size for b in self.b))

    # ----- forward / backward -------------------------------------------------
    def _forward(self, X: np.ndarray):
        acts = [X]
        h = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            h = z if i == last else np.tanh(z)
            acts.append(h)
        return acts

    def _step(self, X: np.ndarray, lr: float, beta1=0.9, beta2=0.999, eps=1e-8) -> float:
        acts = self._forward(X)
        out = acts[-1]
        n = X.shape[0]
        delta = 2.0 * (out - X) / (n * X.shape[1])
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:
                delta = (delta @ self.W[i].T) * (1.0 - acts[i] ** 2)
        self._t += 1
        params = self.W + self.b
        grads = gW + gb
        for j, (p, g) in enumerate(zip(params, grads)):
            self._m[j] = beta1 * self._m[j] + (1 - beta1) * g
            self._v[j] = beta2 * self._v[j] + (1 - beta2) * g * g
            mhat = self._m[j] / (1 - beta1 ** self._t)
            vhat = self._v[j] / (1 - beta2 ** self._t)
            p -= lr * mhat / (np.sqrt(vhat) + eps)
        return float(np.mean((out - X) ** 2))

    # ----- public API ---------------------------------------------------------
    def fit(self, X: np.ndarray, epochs: int = 60, batch: int = 64, lr: float = 3e-3,
            refit_scaler: bool = True) -> list[float]:
        X = np.asarray(X, dtype=float)
        if refit_scaler:
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-8
        Z = (X - self.mu) / self.sd
        losses = []
        for _ in range(epochs):
            idx = self.rng.permutation(len(Z))
            ep = []
            for s in range(0, len(Z), batch):
                ep.append(self._step(Z[idx[s:s + batch]], lr))
            losses.append(float(np.mean(ep)))
        return losses

    def score(self, X: np.ndarray) -> np.ndarray:
        """Reconstruction error (MSE in standardised feature space) per row."""
        Z = (np.atleast_2d(np.asarray(X, dtype=float)) - self.mu) / self.sd
        out = self._forward(Z)[-1]
        return np.mean((out - Z) ** 2, axis=1)
