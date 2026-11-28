"""Frame-rate composition of a dataset (paper Sec. 3.2, Observation 1).

Reads only the container metadata (OpenCV CAP_PROP_FPS, rounded to 3 decimals; no decoding),
which is the frame rate LADDER uses for resampling. Prints the frame rates per folder and the
videos outside [20, 50] fps that the pipeline drops. Optionally writes a {path: fps} json.

    python scripts/check_fps.py --root <AVLips>
    python scripts/check_fps.py --root <PolyGlotFake> --depth 3 --out fps_pgf.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

from ladder.datasets import VIDEO_EXT
from ladder.resample import MAX_FPS, MIN_FPS


def scan(root):
    import cv2
    vids = [os.path.join(dp, fn) for dp, _, fns in os.walk(root) for fn in fns
            if fn.lower().endswith(VIDEO_EXT)]
    print(f"{len(vids)} videos")
    out, bad = {}, []
    for i, p in enumerate(vids, 1):
        cap = cv2.VideoCapture(p)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        cap.release()
        if 0 < fps <= 240:
            out[os.path.relpath(p, root).replace("\\", "/")] = round(fps, 3)
        else:
            bad.append(p)
        if i % 1000 == 0:
            print(f"  {i}/{len(vids)}", flush=True)
    if bad:
        print(f"{len(bad)} videos without a valid frame rate, e.g. {bad[:3]}")
    return out


def summarize(table, depth):
    groups = defaultdict(Counter)
    for k, v in table.items():
        parts = k.split("/")
        groups["/".join(parts[:depth]) if len(parts) > depth else "(root)"][v] += 1
    print(f"\n{'group':<44}{'n':>7}   frame rates")
    for name in sorted(groups):
        c = groups[name]
        comp = ", ".join(f"{a} x{b}" for a, b in c.most_common(6))
        out = sum(b for a, b in c.items() if not MIN_FPS <= a <= MAX_FPS)
        print(f"{name:<44}{sum(c.values()):>7}   {comp}" + (f"   (outside band: {out})" if out else ""))
    allc = sum(groups.values(), Counter())
    tot = sum(allc.values())
    n25 = sum(b for a, b in allc.items() if abs(a - 25.0) < 0.05)
    print(f"\nall: {tot} videos, {100.0 * n25 / tot:.1f}% at 25 fps")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--depth", type=int, default=2, help="group by the first N path components")
    ap.add_argument("--out", default=None, help="optional json {relative path: fps}")
    a = ap.parse_args()
    table = scan(a.root)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(table, f, indent=0)
        print(f"-> {a.out}")
    summarize(table, a.depth)


if __name__ == "__main__":
    main()
