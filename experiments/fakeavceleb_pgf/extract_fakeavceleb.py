"""FakeAVCeleb window features for System B (the extraction used for the paper; how it differs
from the main pipeline: see README.md in this folder).

    python experiments/fakeavceleb_pgf/extract_fakeavceleb.py --root <FakeAVCeleb_v1.2> \
        --out features/fakeavceleb --workers 10

Reads RealVideo-RealAudio/, FakeVideo-FakeAudio/ and FakeVideo-RealAudio/ under --root and writes
<out>/fakeavceleb_features.npz (seq, region, stat, labels). Finished shards are skipped on a rerun.
"""

from __future__ import annotations

import argparse
import glob
import multiprocessing as mproc
import os
import time

import numpy as np

from ladder.features import STRIDE, WINDOW
from ladder.landmarks import REGION_POS, FaceLandmarker

REAL_DIRS = ["RealVideo-RealAudio"]
FAKE_DIRS = ["FakeVideo-FakeAudio", "FakeVideo-RealAudio"]
REGION_EPS = 1e-8


def features(y):
    """y: (25, 64) float32 -> seq (25, 256), region (8,), stat (256,)."""
    dy, d2y, d3y = (np.diff(y, n=k, axis=0) for k in (1, 2, 3))
    seq = np.concatenate([y, np.concatenate([dy[:1], dy], 0),
                          np.concatenate([d2y[:1], d2y[:1], d2y], 0),
                          np.concatenate([d3y[:1], d3y[:1], d3y[:1], d3y], 0)], 1)
    s0 = y.std(axis=0)
    a_out, a_in = s0[REGION_POS["lower_outer"]].mean(), s0[REGION_POS["lower_inner"]].mean()
    a_up, a_pe = s0[REGION_POS["upper"]].mean(), s0[REGION_POS["perioral"]].mean()
    e = REGION_EPS
    region = np.array([a_out / (a_up + e), a_in / (a_up + e), a_out / (a_in + e),
                       a_pe / (a_up + e), a_out / (a_pe + e), a_out, a_up,
                       (a_out - a_up) / (a_out + a_up + e)], dtype=np.float32)
    stat = np.concatenate([s0, dy.std(0), d2y.std(0), d3y.std(0)])
    return seq.astype(np.float32), region, stat.astype(np.float32)


def video_windows(path, lm):
    """Windows on the original frame indices; a window with a missed frame is skipped."""
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ys, fi = {}, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        try:
            c = lm.lips(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if c is not None:
                ys[fi] = c[:, 1]
        except Exception:
            pass
        fi += 1
    cap.release()
    if len(ys) < WINDOW:
        return []
    out = []
    for st in range(0, total - WINDOW, STRIDE):
        ids = range(st, st + WINDOW)
        if all(f in ys for f in ids):
            out.append(features(np.stack([ys[f] for f in ids])))
    return out


def worker(args):
    shard_id, paths, labels, out_dir, task = args
    shard = os.path.join(out_dir, f"shard_{shard_id:04d}.npz")
    if os.path.exists(shard):
        return shard_id, len(paths), 0
    lm = FaceLandmarker(task)
    seq, reg, stat, lab, skipped = [], [], [], [], 0
    for p, l in zip(paths, labels):
        wins = video_windows(p, lm)
        skipped += not wins
        for s, r, t in wins:
            seq.append(s); reg.append(r); stat.append(t); lab.append(l)
    np.savez_compressed(
        shard,
        seq=np.stack(seq) if seq else np.zeros((0, WINDOW, 256), np.float32),
        region=np.stack(reg) if reg else np.zeros((0, 8), np.float32),
        stat=np.stack(stat) if stat else np.zeros((0, 256), np.float32),
        labels=np.array(lab, dtype=np.int64))
    return shard_id, len(paths), skipped


def collect(root):
    real, fake = [], []
    for dirs, out in ((REAL_DIRS, real), (FAKE_DIRS, fake)):
        for d in dirs:
            path = os.path.join(root, d)
            if not os.path.isdir(path):
                print(f"warning: {path} not found, skipped")
                continue
            out.extend(sorted(glob.glob(os.path.join(path, "**", "*.mp4"), recursive=True)))
    print(f"real {len(real)} / fake {len(fake)} videos")
    return real + fake, [0] * len(real) + [1] * len(fake)


def merge(out_dir):
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(out_dir, "shard_*.npz")))]
    parts = [d for d in parts if d["seq"].shape[0]]
    out = {k: np.concatenate([d[k] for d in parts]) for k in ("seq", "region", "stat", "labels")}
    path = os.path.join(out_dir, "fakeavceleb_features.npz")
    np.savez_compressed(path, **out)
    print(f"{len(out['labels'])} windows (real {(out['labels'] == 0).sum()} / "
          f"fake {(out['labels'] == 1).sum()}) -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="features/fakeavceleb")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--task", default="face_landmarker.task")
    ap.add_argument("--merge_only", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if not a.merge_only:
        paths, labels = collect(a.root)
        n = len(paths)
        size = max(1, n // a.workers)
        shards = [(i, paths[i * size:(i + 1) * size if i < a.workers - 1 else n],
                   labels[i * size:(i + 1) * size if i < a.workers - 1 else n], a.out, a.task)
                  for i in range(a.workers)]
        t0 = time.time()
        with mproc.Pool(a.workers) as pool:
            for sid, nv, sk in pool.imap_unordered(worker, shards):
                print(f"  shard {sid:04d}: {nv} videos, {sk} without windows, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    merge(a.out)


if __name__ == "__main__":
    mproc.set_start_method("spawn", force=True)
    main()
