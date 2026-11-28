"""Frame-rate normalization and windowing (paper Sec. 3.2 and 4.2).

Each run of consecutive detected frames is resampled to 25 fps with a band-limited polyphase
resampler (scipy.signal.resample_poly, padtype="line": linear extension at the run ends) before
any difference or standard deviation is computed. Videos outside [20, 50] fps are dropped.
Windows: 25 frames (1.00 s), stride 5.

Why resampling and not rescaling sigma^(k) by (fps/25)^k: a 25-frame window lasts 1.00 s at
25 fps but 0.83 s at 30 fps, which changes sigma^(0) and the region features too. Rescaling
cannot fix the window length.
"""

from __future__ import annotations

import json
import os
import warnings
from collections import defaultdict
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from .features import WINDOW

TARGET_FPS = 25.0
MIN_FPS, MAX_FPS = 20.0, 50.0          # closed band
FPS_TOL = 0.05
MAX_KERNEL = 25


def in_band(fps: float) -> bool:
    return MIN_FPS <= fps <= MAX_FPS


def choose_ratio(fps: float, target_fps: float = TARGET_FPS, tol: float = FPS_TOL,
                 max_denominator: int = 200, max_kernel: int = MAX_KERNEL):
    """Smallest (up, down) whose achieved rate is close to the target.

    First choice: nearly exact (within 0.005 fps) with up, down <= 32 (24 -> 25/24).
    Otherwise: within 0.05 fps with the smallest max(up, down) (29.97 -> 5/6, 23.976 -> 24/23).
    A large up/down would give a FIR filter longer than a window.
    """
    if fps <= 0:
        raise ValueError(f"invalid fps {fps}")
    cands, seen = [], set()
    for d in range(1, max_denominator + 1):
        frac = Fraction(target_fps / fps).limit_denominator(d)
        up, down = frac.numerator, frac.denominator
        if up <= 0 or (up, down) in seen:
            continue
        seen.add((up, down))
        cands.append((up, down, fps * up / down))
    tight = [c for c in cands if abs(c[2] - target_fps) <= 0.005 and max(c[0], c[1]) <= 32]
    loose = [c for c in cands if abs(c[2] - target_fps) <= tol]
    pool = tight or loose
    if not pool:
        raise ValueError(f"fps {fps}: no rational approximation within {tol} fps")
    up, down, achieved = min(pool, key=lambda c: max(c[0], c[1]))
    support = 10.0 * max(up, down) / up         # filter half length in input frames
    if support > max_kernel:
        warnings.warn(f"fps {fps}: up/down {up}/{down}, filter support ~{support:.0f} frames")
    return up, down, achieved


def resample_trajectory(y: np.ndarray, fps: float, target_fps: float = TARGET_FPS) -> np.ndarray:
    """One continuous run (T, n) at `fps` -> (T', n) at `target_fps`, float64."""
    y = np.asarray(y, dtype=np.float64)
    if not in_band(fps):
        raise ValueError(f"fps {fps} outside [{MIN_FPS}, {MAX_FPS}]")
    if abs(fps - target_fps) < 1e-6:
        return y.copy()
    up, down, _ = choose_ratio(fps, target_fps)
    return resample_poly(y, up, down, axis=0, padtype="line")


def split_runs(frame_idx: np.ndarray, y: np.ndarray, min_len: int = 2) -> list[np.ndarray]:
    """Split detected frames into runs of consecutive frame indices (no interpolation)."""
    if len(frame_idx) == 0:
        return []
    order = np.argsort(frame_idx)
    frame_idx, y = np.asarray(frame_idx)[order], np.asarray(y)[order]
    breaks = np.where(np.diff(frame_idx) != 1)[0] + 1
    return [y[r] for r in np.split(np.arange(len(frame_idx)), breaks) if len(r) >= min_len]


def resample_runs(runs: list[np.ndarray], fps: float, target_fps: float = TARGET_FPS,
                  window: int = WINDOW) -> list[np.ndarray]:
    """Resample every run; keep runs that give at least one window. Output float32."""
    need_raw = int(np.ceil((window + 1) * fps / target_fps))
    out = []
    for seg in runs:
        if seg.shape[0] < need_raw:
            continue
        r = resample_trajectory(seg, fps, target_fps)
        if r.shape[0] > window:
            out.append(r.astype(np.float32))
    return out


# -- frame rate per video --------------------------------------------
class FpsTable:
    """Per-video frame rates from a json {relative path: fps}.

    Lookup is by path suffix (longest first, up to 4 components), because callers pass absolute
    paths or ids such as "0_real/123.mp4". A suffix that matches several files with different
    frame rates raises KeyError instead of guessing.
    """

    MAX_DEPTH = 4

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, list):
            raw = {r["path"]: r["fps"] for r in raw}
        elif raw and isinstance(next(iter(raw.values())), dict):
            raw = {k: v["fps"] for k, v in raw.items()}
        self.raw = {k: float(v) for k, v in raw.items()}
        self._suffix = [defaultdict(set) for _ in range(self.MAX_DEPTH + 1)]
        for p, v in self.raw.items():
            parts = _canon(p).split("/")
            for d in range(1, self.MAX_DEPTH + 1):
                self._suffix[d]["/".join(parts[-d:])].add(v)
                if d >= len(parts):
                    break

    def get(self, video_path: str) -> float:
        parts = _canon(video_path).split("/")
        for d in range(min(self.MAX_DEPTH, len(parts)), 0, -1):
            cands = self._suffix[d].get("/".join(parts[-d:]))
            if not cands:
                continue
            if len(cands) == 1:
                return next(iter(cands))
            if d == 1:
                raise KeyError(f"{video_path}: file name matches several frame rates")
        raise KeyError(f"no frame rate for {video_path}")


def _canon(p: str) -> str:
    return os.path.normcase(os.path.normpath(p)).replace("\\", "/")


def resolve_fps(path: str, container_fps: float, table: FpsTable | None = None):
    """Frame rate of a video: OpenCV's container value (CAP_PROP_FPS) rounded to 3 decimals.
    This is how the frame-rate table of the paper was made (scripts/check_fps.py), so no table
    is needed. An optional table {path: fps} takes precedence."""
    if table is not None:
        try:
            return table.get(path), "table"
        except KeyError:
            pass
    if container_fps and 0 < container_fps <= 240:
        return round(float(container_fps), 3), "container"
    return None, "missing"
