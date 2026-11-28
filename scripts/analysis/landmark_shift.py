"""How much do the lip landmarks move under each degradation of Table 4?

Compares the caches of every degraded condition with a reference condition (default: the
original CRF=23 videos), window by window. No landmark is re-extracted. The degradations keep frame
rate and frame count, so a video gives the same windows in the same order whenever the face is
found on the same frames; videos whose window count differs are skipped and counted.

seq[:, :64] is the normalized vertical coordinate, so offset and jitter are in mouth widths:
    offset  mean |y_deg - y_ref|                      how far the landmarks move
    jitter  std over time of diff(y_deg - y_ref)      frame-to-frame noise added by the degradation
    sigma3  mean sigma^(3) degraded / mean sigma^(3) reference

Caches: <cache_dir>/<cond>_<generator>_resample25.pkl (build_cache.py with --cond <cond>).
    python scripts/analysis/landmark_shift.py --cache_dir caches/lst_robust --ref CRF23 \
        --landmarks "landmarks/lst_robust/{cond}"
--landmarks (optional) adds the share of frames with a face, from the extract_landmarks.py output.
Paper: offset at most 0.029 mouth widths; under noise 20 sigma^(3) grows 2.39x (real) / 2.31x (fake).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import OrderedDict, defaultdict

import numpy as np

from ladder.data import load_cache
from ladder.features import N_LM

SUFFIX = "_resample25.pkl"


def load_by_video(path):
    ys, lab = OrderedDict(), {}
    for s in load_cache(path):
        ys.setdefault(s["video"], []).append(np.asarray(s["seq"], dtype=np.float32)[:, :N_LM])
        lab[s["video"]] = int(s["label"])
    return {v: np.stack(w) for v, w in ys.items()}, lab


def list_caches(cache_dir):
    out = defaultdict(dict)
    for p in glob.glob(os.path.join(cache_dir, "*" + SUFFIX)):
        cond, _, gen = os.path.basename(p)[: -len(SUFFIX)].partition("_")
        if gen:
            out[cond][gen] = p
    return out


def detect_rate(pattern, cond):
    if not pattern:
        return float("nan")
    fr = dt = 0
    for p in glob.glob(os.path.join(pattern.format(cond=cond), "**", "*.npz"), recursive=True):
        z = np.load(p)
        fr += int(z["total_frames"])
        dt += len(z["frame_idx"])
    return dt / fr if fr else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--ref", default="CRF23")
    ap.add_argument("--landmarks", default=None, help='e.g. "landmarks/lst_robust/{cond}"')
    ap.add_argument("--csv", default="landmark_shift.csv")
    a = ap.parse_args()

    caches = list_caches(a.cache_dir)
    if a.ref not in caches:
        raise SystemExit(f"reference {a.ref!r} not in {a.cache_dir}; found {sorted(caches)}")
    ref, ref_lab = {}, {}
    for _, p in sorted(caches[a.ref].items()):
        y, lab = load_by_video(p)
        for v in y:
            if v not in ref:
                ref[v], ref_lab[v] = y[v], lab[v]
    print(f"reference {a.ref}: {len(ref)} videos")

    rows = []
    for cond in sorted(c for c in caches if c != a.ref):
        seen, acc, skipped, missing = set(), defaultdict(list), 0, 0
        for _, p in sorted(caches[cond].items()):
            y, _ = load_by_video(p)
            for v, yd in y.items():
                if v in seen:
                    continue
                seen.add(v)
                if v not in ref:
                    missing += 1
                    continue
                yr = ref[v]
                if yd.shape != yr.shape:
                    skipped += 1
                    continue
                d, grp = yd - yr, "real" if ref_lab[v] == 0 else "fake"
                acc[(grp, "offset")].append(float(np.abs(d).mean()))
                acc[(grp, "jitter")].append(float(np.diff(d, axis=1).std(axis=1).mean()))
                s3d = np.diff(yd, n=3, axis=1).std(axis=1).mean()
                s3r = np.diff(yr, n=3, axis=1).std(axis=1).mean()
                acc[(grp, "sigma3")].append(float(s3d / max(s3r, 1e-12)))
        row = {"condition": cond, "detected": detect_rate(a.landmarks, cond),
               "videos": len(acc[("real", "offset")]) + len(acc[("fake", "offset")]),
               "skipped": skipped, "missing_in_ref": missing}
        for grp in ("real", "fake"):
            for m in ("offset", "jitter", "sigma3"):
                v = acc[(grp, m)]
                row[f"{grp}_{m}"] = float(np.mean(v)) if v else float("nan")
        rows.append(row)

    print(f"\n{'condition':<12}{'detected':>10}{'videos':>8}{'skip':>6}{'offset R/F':>16}"
          f"{'jitter R/F':>16}{'sigma3 R/F':>14}")
    for r in rows:
        print(f"{r['condition']:<12}{r['detected']:>10.4%}{r['videos']:>8}{r['skipped']:>6}"
              f"{r['real_offset']:>8.4f}/{r['fake_offset']:.4f}"
              f"{r['real_jitter']:>8.4f}/{r['fake_jitter']:.4f}"
              f"{r['real_sigma3']:>8.3f}/{r['fake_sigma3']:.3f}")
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.csv}")


if __name__ == "__main__":
    main()
