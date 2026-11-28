"""Step 2: resample the trajectories to 25 fps, cut windows (T=25, stride 5), compute the inputs.

    python scripts/build_cache.py --landmarks landmarks/avlips --root <AVLips> --layout avlips \
        --out caches/avlips_resample25.pkl
    python scripts/build_cache.py --landmarks landmarks/lst_crf23 --root <LST CRF=23> \
        --layout lipsynctimit --cond CRF23 --out caches/lst
        -> caches/lst/CRF23_<generator>_resample25.pkl  (real videos + that generator's fakes)
    python scripts/build_cache.py --landmarks landmarks/pgf --root <PGF> --layout manifest \
        --manifest manifests/pgf.csv --out caches/pgf_resample25.pkl

The frame rate of each video is OpenCV's container value rounded to 3 decimals, as for the
paper (an optional --fps_json table {path: fps} takes precedence). Videos outside [20, 50] fps are
dropped. A csv log next to the output lists the windows per
video (0 = dropped). --fps_mode none skips resampling (only for the cost-of-resampling check).
"""

from __future__ import annotations

import argparse
import re
import csv
import os
from collections import Counter, defaultdict

import numpy as np

from ladder.data import save_cache
from ladder.datasets import LST_GENERATORS, list_videos
from ladder.features import WINDOW, window_features, window_starts
from ladder.landmarks import REGION_POS
from ladder.resample import FpsTable, in_band, resample_runs, resolve_fps, split_runs


def video_windows(npz_path, video_path, fps_table, fps_mode):
    z = np.load(npz_path)
    frame_idx, y = z["frame_idx"], z["y"]
    if len(frame_idx) < WINDOW or int(z["total_frames"]) < WINDOW:
        return [], "no window (no face or too short)"
    if fps_mode == "none":                     # native frame rate, windows without missed frames
        have = set(frame_idx.tolist())
        pos = {f: i for i, f in enumerate(frame_idx.tolist())}
        wins = [y[[pos[f] for f in range(st, st + WINDOW)]]
                for st in range(0, int(z["total_frames"]) - WINDOW, 5)
                if all(f in have for f in range(st, st + WINDOW))]
    else:
        fps, _ = resolve_fps(video_path, float(z["container_fps"]), fps_table)
        if fps is None:
            return [], "no frame rate"
        if not in_band(fps):
            return [], f"fps {fps:.2f} outside band"
        wins = [run[st:st + WINDOW] for run in resample_runs(split_runs(frame_idx, y), fps)
                for st in window_starts(len(run))]
    out = [window_features(w, REGION_POS) for w in wins]
    return out, "" if out else "no window (no face or too short)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--landmarks", required=True, help="folder written by extract_landmarks.py")
    ap.add_argument("--root", required=True)
    ap.add_argument("--layout", required=True, choices=["avlips", "lipsynctimit", "manifest"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--only", default=None,
                    help="regex on the relative path, e.g. 'RealVideo|IP_LAP' for a subset")
    ap.add_argument("--out", required=True, help=".pkl file, or a folder for --layout lipsynctimit")
    ap.add_argument("--cond", default="CRF23", help="condition name in the LipSyncTIMIT file names")
    ap.add_argument("--fps_mode", default="resample", choices=["resample", "none"])
    ap.add_argument("--fps_json", default=None, help="optional {path: fps} table (not needed)")
    a = ap.parse_args()

    fps_table = FpsTable(a.fps_json) if a.fps_json else None
    vids = list_videos(a.root, a.layout, a.manifest)
    if a.only:
        vids = [v for v in vids if re.search(a.only, v["rel"])]
    per_video, log = {}, []
    for i, v in enumerate(vids, 1):
        p = os.path.join(a.landmarks, v["rel"] + ".npz")
        if not os.path.exists(p):
            log.append((v["rel"], v["label"], 0, "no landmark file"))
            continue
        wins, why = video_windows(p, os.path.join(a.root, v["rel"]), fps_table, a.fps_mode)
        for w in wins:
            w.update(label=v["label"], video=v["rel"])
            if v["group"]:
                w["group"] = v["group"]
            if v["lang"]:
                w["lang"] = v["lang"]
        per_video[v["rel"]] = (v, wins)
        log.append((v["rel"], v["label"], len(wins), why))
        if i % 500 == 0 or i == len(vids):
            print(f"  {i}/{len(vids)}", flush=True)

    sfx = "_resample25" if a.fps_mode == "resample" else ""
    if a.layout == "lipsynctimit":
        os.makedirs(a.out, exist_ok=True)
        real = [w for v, ws in per_video.values() if v["label"] == 0 for w in ws]
        for g in LST_GENERATORS:
            fake = [w for v, ws in per_video.values() if v["group"] == g for w in ws]
            if fake:
                path = os.path.join(a.out, f"{a.cond}_{g}{sfx}.pkl")
                save_cache(real + fake, path)
                print(f"{path}: {len(real) + len(fake)} windows")
        log_path = os.path.join(a.out, f"{a.cond}{sfx}_log.csv")
    else:
        samples = [w for _, ws in per_video.values() for w in ws]
        save_cache(samples, a.out)
        n_vid = Counter(v["label"] for v, ws in per_video.values() if ws)
        print(f"{a.out}: {len(samples)} windows, {sum(n_vid.values())} videos "
              f"(real {n_vid[0]} / fake {n_vid[1]})")
        log_path = os.path.splitext(a.out)[0] + "_log.csv"

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "windows", "note"])
        w.writerows(log)
    dropped = defaultdict(int)
    for _, _, n, why in log:
        if n == 0:
            dropped[why.split(" ")[0]] += 1
    print(f"dropped: {dict(dropped)}  (log: {log_path})")
    if a.layout == "avlips":
        print("paper: 6,981 AVLips videos (3,101 real / 3,880 fake), 221,807 windows")


if __name__ == "__main__":
    main()
