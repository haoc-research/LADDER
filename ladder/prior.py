"""Prior score p (paper Sec. 4.5, Eq. 6).

p is the mean of the 192 slope features, each standardized with its mean and standard deviation
over the windows of real training videos. This is a projection onto the all-ones direction. It
needs no fake video and no training. The other directions are the candidates of Table 3b.
"""

from __future__ import annotations

import numpy as np

from .features import log_ladder

DIRECTIONS = {
    # all-ones direction over the three log ratios (the paper's prior score)
    "all192": lambda L: np.concatenate([L[..., k, :] - L[..., 0, :] for k in (1, 2, 3)], axis=-1),
    "vel_disp": lambda L: L[..., 1, :] - L[..., 0, :],
    "acc_disp": lambda L: L[..., 2, :] - L[..., 0, :],
    "jerk_disp": lambda L: L[..., 3, :] - L[..., 0, :],
    "mag": lambda L: L.reshape(*L.shape[:-2], -1),     # log amplitude of all orders (no ratio)
}


def prior_direction(raw: np.ndarray, mode: str = "all192") -> np.ndarray:
    """raw stat (..., 256) -> the features averaged by the prior score of direction `mode`."""
    return DIRECTIONS[mode](log_ladder(raw))


class PriorScorer:
    """Per-feature standardization fitted on real training windows, then the mean."""

    def __init__(self, mode: str = "all192"):
        self.mode = mode
        self.mu = self.tau = None

    def fit(self, raw_real: np.ndarray) -> "PriorScorer":
        f = prior_direction(raw_real, self.mode)
        self.mu, self.tau = f.mean(0), f.std(0)
        self.tau[self.tau < 1e-8] = 1.0
        return self

    def __call__(self, raw: np.ndarray) -> np.ndarray:
        return ((prior_direction(raw, self.mode) - self.mu) / self.tau).mean(-1)

    def state(self) -> dict:
        return {"mode": self.mode, "mu": self.mu.tolist(), "tau": self.tau.tolist()}

    @classmethod
    def from_state(cls, d: dict) -> "PriorScorer":
        p = cls(d["mode"])
        p.mu, p.tau = np.asarray(d["mu"]), np.asarray(d["tau"])
        return p
