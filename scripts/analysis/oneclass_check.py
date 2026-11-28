"""One-class scoring on LipSyncTIMIT (paper Sec. 3.3, "Amplitude is also not suitable for
one-class detection") and the slope-amplitude correlation among real videos.

Real videos are split in half by a stable hash of their id: one half fits the real-only scorers,
the other half is evaluated together with all fakes. Every scorer is evaluated on the same
held-out real videos. Per video, features are the mean over its windows.

    amplitude      mean log sigma over all 256 values (signed)
    slope          mean (log sigma^3 - log sigma^0) (signed, untrained)
    dist_mean      |z(amplitude)|, z fitted on the real half: distance from the real mean
    maha_11d       Mahalanobis distance on 3 mean slopes + 8 region features
    maha_192       Mahalanobis distance on the 192 slope features (Ledoit-Wolf)

    python scripts/analysis/oneclass_check.py --cache_dir caches/lst

Paper (CRF=23): 98 real videos for fitting, 104 for evaluation; distance from the real mean
0.505 (dist_mean), Mahalanobis 0.485 (maha_192); slope vs amplitude among real videos r = +0.34.
"""

from __future__ import annotations

import argparse
import glob
import os
import zlib
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from ladder.data import load_cache, region_of
from ladder.features import EPS, N_LM

KEYS = ("amplitude", "slope", "dist_mean", "maha_11d", "maha_192")


def per_video(samples):
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0, 0])
    for s in samples:
        L = np.log(np.maximum(np.asarray(s["stat"], np.float64).reshape(4, N_LM), EPS))
        shape = np.concatenate([L[1] - L[0], L[2] - L[0], L[3] - L[0]])
        compact = np.concatenate([shape.reshape(3, N_LM).mean(1), np.asarray(region_of(s), np.float64)])
        a = acc[s["video"]]
        a[0] = a[0] + shape
        a[1] = a[1] + compact
        a[2] += L.mean()
        a[3] += 1
        a[4] = int(s["label"])
    return {v: (a[0] / a[3], a[1] / a[3], a[2] / a[3], a[4]) for v, a in acc.items()}


def is_fit(video):
    """Stable half split; hashes "real/<file name>" so any id prefix gives the paper's split."""
    key = "real/" + os.path.basename(str(video).replace("\\", "/"))
    return zlib.crc32(key.encode()) % 1000 < 500


def mahalanobis(X_fit):
    from sklearn.covariance import LedoitWolf
    mu = X_fit.mean(0)
    P = np.linalg.pinv(LedoitWolf().fit(X_fit - mu).covariance_)
    return lambda X: np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", X - mu, P, X - mu), 0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--conds", nargs="*", default=["CRF23", "CRF40"])
    a = ap.parse_args()

    for cond in a.conds:
        files = sorted(glob.glob(os.path.join(a.cache_dir, f"{cond}_*_resample25.pkl")))
        if not files:
            print(f"{cond}: no caches")
            continue
        reals, fakes = {}, {}
        for p in files:
            gen = os.path.basename(p)[len(cond) + 1: -len("_resample25.pkl")]
            for v, t in per_video(load_cache(p)).items():
                (reals if t[3] == 0 else fakes.setdefault(gen, {}))[v] = t
        fit = sorted(v for v in reals if is_fit(v))
        ev = sorted(v for v in reals if not is_fit(v))
        stack = lambda src, vids, i: np.stack([src[v][i] for v in vids])
        sc192 = mahalanobis(stack(reals, fit, 0))
        sc11 = mahalanobis(stack(reals, fit, 1))
        amp_fit = np.array([reals[v][2] for v in fit])
        mu, sd = amp_fit.mean(), amp_fit.std() or 1.0

        def scores(src, vids):
            sh, cp = stack(src, vids, 0), stack(src, vids, 1)
            amp = np.array([src[v][2] for v in vids])
            return {"amplitude": amp, "slope": sh[:, 2 * N_LM:].mean(1),
                    "dist_mean": np.abs((amp - mu) / sd), "maha_11d": sc11(cp), "maha_192": sc192(sh)}

        R = scores(reals, ev)
        print(f"\n== {cond}: real videos {len(reals)} (fit {len(fit)} / evaluate {len(ev)}) ==")
        print(f"{'generator':<18}" + "".join(f"{k:>11}" for k in KEYS))
        agg = defaultdict(list)
        for g in sorted(fakes):
            Fv = sorted(fakes[g])
            F = scores(fakes[g], Fv)
            y = np.r_[np.zeros(len(ev)), np.ones(len(Fv))]
            row = {k: roc_auc_score(y, np.r_[R[k], F[k]]) for k in KEYS}
            print(f"{g:<18}" + "".join(f"{row[k]:>11.4f}" for k in KEYS))
            for k in KEYS:
                agg[k].append(row[k])
        print(f"{'mean':<18}" + "".join(f"{np.mean(agg[k]):>11.4f}" for k in KEYS))
        r = float(np.corrcoef(R["slope"], R["amplitude"])[0, 1])
        print(f"slope vs amplitude among held-out real videos: r = {r:+.3f} "
              "(a constant noise floor of the extractor would give r < 0)")


if __name__ == "__main__":
    main()
