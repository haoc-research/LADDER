"""Check ladder/features.py against an existing window cache.

Every window stores its trajectory y in seq[:, :64]. From y alone we recompute seq, region and
stat with ladder.features.window_features and compare with the stored values. This confirms that
the released feature code reproduces the cache used for the paper. It needs no video.

    python scripts/verify_cache.py --cache caches/avlips_resample25.pkl --n 2000
"""

from __future__ import annotations

import argparse

import numpy as np

from ladder.data import load_cache, region_of
from ladder.features import N_LM, window_features
from ladder.landmarks import REGION_POS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=2000, help="windows to check")
    a = ap.parse_args()

    samples = load_cache(a.cache)
    pick = np.random.default_rng(0).choice(len(samples), size=min(a.n, len(samples)),
                                           replace=False)
    err = {"seq": [], "region": [], "stat": []}
    for i in pick:
        s = samples[i]
        seq = np.asarray(s["seq"], dtype=np.float32)
        new = window_features(seq[:, :N_LM], REGION_POS)
        ref = {"seq": seq, "region": region_of(s), "stat": s["stat"]}
        for k in err:
            r = np.asarray(ref[k], dtype=np.float64)
            d = np.abs(new[k].astype(np.float64) - r)
            err[k].append((d.max(), float(np.all(d <= 1e-9 + 1e-5 * np.abs(r)))))

    print(f"{len(pick)} windows from {a.cache}")
    ok = True
    for k, v in err.items():
        v = np.array(v)
        print(f"  {k:<7} max abs error {v[:, 0].max():.2e}   windows within tolerance "
              f"{v[:, 1].mean():.1%}")
        ok &= bool(v[:, 1].all())
    print("-> the feature code reproduces this cache" if ok else
          "-> MISMATCH: the cache was built with different feature code")


if __name__ == "__main__":
    main()
