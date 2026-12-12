"""Simplified multi-carrier downlink NOMA weighted-sum-rate (WSR) model.

This is a compact, self-contained model for demonstrating TAO on the WSR
problem of the paper: a base station distributes a power budget ``p_max`` over
``N`` subcarriers; on every subcarrier the two users with the best weighted
channel gains are superposed (M = 2) and decoded with SIC. The power split
within a subcarrier is found by a small grid search. It illustrates the
problem structure and is not intended to reproduce the paper's figures.
"""
from __future__ import annotations

import numpy as np


class NomaWSR:
    def __init__(self, n_users=5, n_sub=10, bandwidth=1e6, p_max=1.0,
                 noise=1e-9, weights=None, seed=0, grid=21):
        rng = np.random.default_rng(seed)
        self.K, self.N = n_users, n_sub
        self.Wn = bandwidth / n_sub
        self.p_max = p_max
        self.noise = noise * self.Wn / 1e6 if noise else 1e-15
        self.w = np.ones(n_users) if weights is None else np.asarray(weights, float)
        # Rayleigh small-scale fading times a distance-based path loss
        dist = rng.uniform(50, 300, n_users)
        pl = 1e-3 * dist ** -3.0
        self.G = pl[:, None] * rng.exponential(1.0, (n_users, n_sub))
        self.split = np.linspace(0.5, 1.0, grid)  # share for the weak user

    def subcarrier_rate(self, n: int, P: float) -> float:
        """Best weighted rate (bit/s) on subcarrier n with total power P (SCUS)."""
        if P <= 0:
            return 0.0
        g = self.G[:, n] / self.noise
        best = 0.0
        for a in range(self.K):
            # single-user option
            best = max(best, self.w[a] * self.Wn * np.log2(1 + P * g[a]))
            for b in range(a + 1, self.K):
                strong, weak = (a, b) if g[a] >= g[b] else (b, a)
                for s in self.split:
                    pw, ps = s * P, (1 - s) * P
                    r_weak = self.Wn * np.log2(1 + pw * g[weak] / (ps * g[weak] + 1))
                    r_strong = self.Wn * np.log2(1 + ps * g[strong])
                    best = max(best, self.w[weak] * r_weak + self.w[strong] * r_strong)
        return best

    def wsr(self, P) -> float:
        """Weighted sum rate in Mbps for a per-subcarrier power vector P."""
        P = np.asarray(P, dtype=float)
        return sum(self.subcarrier_rate(n, P[n]) for n in range(self.N)) / 1e6

    def repair(self, P) -> np.ndarray:
        """Project P onto {P >= 0, sum(P) = p_max}."""
        P = np.maximum(np.asarray(P, dtype=float), 0.0)
        s = P.sum()
        return np.full(self.N, self.p_max / self.N) if s <= 0 else P * self.p_max / s
