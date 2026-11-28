"""Per-window inputs (paper Sec. 4.3).

For a window y of shape (25, 64) (normalized vertical coordinates at 25 fps, float32):

    stat   (256,)    derivative ladder sigma^(k)_i = std_t(Delta^k y_i), k = 0..3, order-major:
                     [sigma^(0) x64 | sigma^(1) x64 | sigma^(2) x64 | sigma^(3) x64]   (Eq. 1)
    region (8,)      ratios of the mean sigma^(0) of the four lip regions                 (Eq. 3)
    seq    (25, 256) [y, Delta y, Delta^2 y, Delta^3 y]; each difference is padded at the
                     front by repeating its first row                                     (Eq. 4)
    slope  (192,)    s = log sigma^(k) - log sigma^(0), k = 1..3 (from stat)             (Eq. 2)

The cache stores the raw `stat`; the slope features and the other feature modes are pure
functions of it (transform_stat), so one cache serves every feature mode.
"""

from __future__ import annotations

import numpy as np

N_LM = 64
N_ORD = 4
WINDOW = 25
STRIDE = 5
SEQ_DIM = N_LM * N_ORD
N_REGION = 8
EPS = 1e-8              # floor before taking logs
REGION_EPS = 1e-6

FEATURE_MODES = ("sigma256", "shape192", "shape192_mag64")
STAT_DIM = {"sigma256": 256, "shape192": 192, "shape192_mag64": 256}


def window_starts(T: int) -> range:
    """Start frames of the windows of a run of T frames. The exclusive upper bound T - WINDOW is
    kept from the code that produced the paper's numbers (the last possible window is not used)."""
    return range(0, T - WINDOW, STRIDE)


def window_features(y: np.ndarray, region_pos: dict) -> dict:
    """All inputs of one window. y: (WINDOW, 64), float32 as produced by resample_runs.
    region_pos: ladder.landmarks.REGION_POS. Computed in the input precision, as in the paper."""
    dy = np.diff(y, n=1, axis=0)
    d2y = np.diff(y, n=2, axis=0)
    d3y = np.diff(y, n=3, axis=0)
    seq = np.concatenate([y,
                          np.concatenate([dy[:1], dy], axis=0),
                          np.concatenate([d2y[:1], d2y[:1], d2y], axis=0),
                          np.concatenate([d3y[:1], d3y[:1], d3y[:1], d3y], axis=0)],
                         axis=1).astype(np.float32)

    s0 = y.std(axis=0)
    a_out = s0[region_pos["lower_outer"]].mean()
    a_in = s0[region_pos["lower_inner"]].mean()
    a_up = s0[region_pos["upper"]].mean()
    a_pe = s0[region_pos["perioral"]].mean()
    e = REGION_EPS
    # Same values as Eq. 3; the order of the last three entries is the order of the code.
    region = np.array([a_out / (a_up + e), a_in / (a_up + e), a_out / (a_in + e),
                       a_pe / (a_up + e), a_out / (a_pe + e), a_out, a_up,
                       (a_out - a_up) / (a_out + a_up + e)], dtype=np.float32)

    stat = np.concatenate([s0, dy.std(axis=0), d2y.std(axis=0), d3y.std(axis=0)]).astype(np.float32)
    return {"seq": seq, "region": region, "stat": stat}


# -- derived features ------------------------------------------------
def sigma_ladder(y: np.ndarray) -> np.ndarray:
    """y: (T, n_points) -> (4, n_points), for the analysis scripts."""
    y = np.asarray(y, dtype=np.float64)
    return np.stack([y.std(0)] + [np.diff(y, n=k, axis=0).std(0) for k in (1, 2, 3)])


def log_ladder(raw: np.ndarray) -> np.ndarray:
    """raw stat (..., 256) -> log sigma (..., 4, 64)."""
    x = np.asarray(raw, dtype=np.float64)
    return np.log(np.maximum(x, EPS)).reshape(*x.shape[:-1], N_ORD, N_LM)


def slope_features(raw: np.ndarray) -> np.ndarray:
    """raw stat (..., 256) -> slope features s (..., 192) = [L1-L0 | L2-L0 | L3-L0]."""
    L = log_ladder(raw)
    return np.concatenate([L[..., k, :] - L[..., 0, :] for k in (1, 2, 3)], axis=-1)


def transform_stat(raw: np.ndarray, mode: str = "shape192") -> np.ndarray:
    """Input of the stat branch.

    shape192        slope features s (the paper's setting)
    shape192_mag64  [s | log sigma^(0)]
    sigma256        raw sigma^(0..3) (the 'raw sigma' row of Sec. 5.3)
    """
    if mode not in FEATURE_MODES:
        raise ValueError(f"unknown feature mode {mode!r}; choose from {FEATURE_MODES}")
    x = np.asarray(raw, dtype=np.float64)
    if x.shape[-1] != N_ORD * N_LM:
        raise ValueError(f"expected {N_ORD * N_LM} values, got {x.shape[-1]}")
    if mode == "sigma256":
        return x.astype(np.float32)
    s = slope_features(x)
    if mode == "shape192":
        return s.astype(np.float32)
    return np.concatenate([s, log_ladder(x)[..., 0, :]], axis=-1).astype(np.float32)
