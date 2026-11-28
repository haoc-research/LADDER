"""Fused score and thresholds (paper Sec. 4.6 and Sec. 6).

    S = z(l) + w * z(p),  w = 1 (fixed in advance)

z(.) standardizes a window score with its mean and standard deviation over the windows of real
training videos. The score of a video is the mean over its windows.

Deployment: a threshold set on the source domain does not transfer. We store each threshold as
k standard deviations above the mean score of real validation videos. On a target domain, the
mean and standard deviation of N unlabeled real videos replace the source values
(recalibration); no fake video and no label are needed.
"""

from __future__ import annotations

import numpy as np

FUSION_WEIGHT = 1.0
FPR_LEVELS = (0.01, 0.05, 0.10)


class ZScore:
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean, self.std = float(mean), float(std) or 1.0

    @classmethod
    def fit(cls, x) -> "ZScore":
        x = np.asarray(x, dtype=np.float64)
        return cls(x.mean(), x.std())

    def __call__(self, x):
        return (np.asarray(x, dtype=np.float64) - self.mean) / self.std

    def state(self):
        return {"mean": self.mean, "std": self.std}


def fuse(z_l, z_p, w: float = FUSION_WEIGHT):
    return np.asarray(z_l) + w * np.asarray(z_p)


# -- thresholds ------------------------------------------------------
def thresholds_from_real(real_video_scores, levels=FPR_LEVELS) -> dict:
    """Thresholds at nominal FPR levels from real-video scores, also as k std above the mean."""
    r = np.asarray(real_video_scores, dtype=np.float64)
    mu, sd = float(r.mean()), float(r.std()) or 1.0
    tau = {str(f): float(np.quantile(r, 1 - f)) for f in levels}
    return {"real_mean": mu, "real_std": sd, "tau": tau,
            "k": {f: (t - mu) / sd for f, t in tau.items()}}


def rates(real, fake, tau):
    """(FPR, TPR) at threshold tau (score > tau means fake)."""
    real, fake = np.asarray(real), np.asarray(fake)
    return float((real > tau).mean()), float((fake > tau).mean())


def recalibrate(real, fake, k: float, n_cal: int, repeats: int = 20, rng=None):
    """Draw n_cal real videos as unlabeled calibration data, set tau = mean + k * std on them,
    evaluate on the remaining real videos and all fakes. Returns an array of (FPR, TPR) rows.
    Pass one shared numpy Generator to reproduce the paper's draws (scripts/recalibrate.py)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    real, fake = np.asarray(real, dtype=np.float64), np.asarray(fake, dtype=np.float64)
    out = []
    for _ in range(repeats):
        idx = rng.permutation(len(real))
        cal, ev = real[idx[:n_cal]], real[idx[n_cal:]]
        tau = cal.mean() + k * (cal.std() or 1.0)
        out.append(rates(ev, fake, tau))
    return np.array(out)
