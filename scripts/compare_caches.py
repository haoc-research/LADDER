"""Compare two window caches video by video (e.g. a rebuilt cache against the paper's cache).

Videos are matched by label, language (if present) and file name, so different id prefixes ("real/x.mp4" vs
"RealVideo/x.mp4") do not matter. For every video in both caches we compare the number of windows
and, window by window, seq, region and stat.

    python scripts/compare_caches.py --a caches/lst/CRF23_IP_LAP_resample25.pkl \
        --b ls_cache/CRF23_IP_LAP_resample25.pkl
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np

from ladder.data import load_cache, region_of


def by_video(path):
    out = defaultdict(list)
    for s in load_cache(path):
        out[(int(s["label"]), str(s.get("lang") or ""),
             os.path.basename(str(s["video"]).replace("\\", "/")))].append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", required=True, help="new cache")
    ap.add_argument("--b", required=True, help="reference cache")
    a = ap.parse_args()

    A, B = by_video(a.a), by_video(a.b)
    common = sorted(set(A) & set(B))
    print(f"videos: new {len(A)}, reference {len(B)}, in both {len(common)}")
    for name, only in (("only in new", set(A) - set(B)), ("only in reference", set(B) - set(A))):
        if only:
            print(f"  {name}: {len(only)}, e.g. {sorted(only)[:3]}")

    same_n, diff_n, exact = 0, [], 0
    err = {"seq": 0.0, "region": 0.0, "stat": 0.0}
    for k in common:
        wa, wb = A[k], B[k]
        if len(wa) != len(wb):
            diff_n.append((k, len(wa), len(wb)))
            continue
        same_n += 1
        v_exact = True
        for x, y in zip(wa, wb):
            for f, ga in (("seq", lambda s: s["seq"]), ("region", region_of), ("stat", lambda s: s["stat"])):
                d = float(np.abs(np.asarray(ga(x), np.float64) - np.asarray(ga(y), np.float64)).max())
                err[f] = max(err[f], d)
                v_exact &= d == 0.0
        exact += v_exact
    print(f"same number of windows: {same_n}/{len(common)} videos; identical windows: {exact}")
    if diff_n:
        print(f"different number of windows: {len(diff_n)} videos, e.g. {diff_n[:3]}")
    print("max abs difference over matched videos: "
          + ", ".join(f"{k} {v:.2e}" for k, v in err.items()))


if __name__ == "__main__":
    main()
