"""Design motivation from the AVLips training split only (paper Sec. 3.3, last two paragraphs).

Reads only the training videos of the split file; no validation or test video, no LipSyncTIMIT,
no PolyGlotFake. Per video, sigma^(k) is the mean over landmarks and windows.

  Q1  How much does motion amplitude vary across real speakers?  (no fake video needed)
  Q2  Are the log ratios between orders more stable than the amplitude?
  Q3  Fake-to-real ratio of sigma^(k) on the training split: amplitude shift or slope shift?
      Also the in-domain single-feature AUCs (amplitude vs slope).
  Q4  Which class is wider in amplitude, real or fake? (one-class assumption)

    python scripts/analysis/design_motivation.py --cache caches/avlips_resample25.pkl

Paper (grouped split): Q1 P90/P10 = 2.2; Q2 0.44 / 0.57 / 0.62; Q3 1.10 (disp) vs 1.17-1.19
(higher orders), AUC 0.649 (amplitude) vs 0.600 (log jerk - log disp); Q4 1.07-1.13.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from ladder.data import load_cache, read_split_csv
from ladder.features import EPS, N_LM

ORDERS = ("disp", "vel", "acc", "jerk")


def per_video_sigma(samples, keep):
    acc = defaultdict(lambda: [np.zeros(4), 0, 0])
    for s in samples:
        if s["video"] in keep:
            a = acc[s["video"]]
            a[0] += np.asarray(s["stat"], dtype=np.float64).reshape(4, N_LM).mean(axis=1)
            a[1] += 1
            a[2] = int(s["label"])
    return {v: (a[0] / a[1], a[2]) for v, a in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split_csv", default="splits/avlips_grouped.csv")
    a = ap.parse_args()

    keep = {v for v, p in read_split_csv(a.split_csv).items() if p == "train"}
    pv = per_video_sigma(load_cache(a.cache), keep)
    S = np.stack([v[0] for v in pv.values()])
    y = np.array([v[1] for v in pv.values()])
    R, F = S[y == 0], S[y == 1]
    logs = lambda x: np.log(np.maximum(x, EPS))
    print(f"training split only: {len(pv)} videos (real {len(R)} / fake {len(F)})")

    print("\nQ1  amplitude across real speakers")
    print(f"{'order':<8}{'median':>10}{'P10':>10}{'P90':>10}{'P90/P10':>9}{'log sd':>8}")
    for k, n in enumerate(ORDERS):
        p10, p50, p90 = np.percentile(R[:, k], [10, 50, 90])
        print(f"{n:<8}{p50:>10.5f}{p10:>10.5f}{p90:>10.5f}{p90 / p10:>9.2f}{np.std(logs(R[:, k])):>8.3f}")

    print("\nQ2  spread across real speakers, relative to the amplitude (log sd ratio)")
    L = logs(R)
    base = np.std(L[:, 0])
    for k, n in ((1, "vel"), (2, "acc"), (3, "jerk")):
        print(f"  log {n} - log disp: {np.std(L[:, k] - L[:, 0]) / base:.2f}")

    print("\nQ3  fake / real ratio of sigma^(k) on the training split")
    ratio = F.mean(0) / R.mean(0)
    print("  " + "  ".join(f"{n} {r:.3f}" for n, r in zip(ORDERS, ratio))
          + f"   slope (jerk/disp) {ratio[3] / ratio[0]:.3f}")
    yy = np.r_[np.zeros(len(R)), np.ones(len(F))]
    lab = logs(np.r_[R, F])
    print(f"  in-domain AUC: amplitude (mean log sigma) {roc_auc_score(yy, lab.mean(1)):.4f}")
    for n, (i, j) in (("log jerk - log disp", (3, 0)), ("log acc - log disp", (2, 0)),
                      ("log vel - log disp", (1, 0))):
        print(f"                 {n:<22}{roc_auc_score(yy, lab[:, i] - lab[:, j]):.4f}")

    print("\nQ4  width of the classes (log sd, real / fake)")
    print("  " + "  ".join(f"{n} {np.std(logs(R[:, k])) / np.std(logs(F[:, k])):.2f}"
                           for k, n in enumerate(ORDERS)))
    print("  > 1: the real class is wider, so real videos are not a compact class for a one-class "
          "distance.")


if __name__ == "__main__":
    main()
