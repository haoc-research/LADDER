"""Does the slope signal depend on MediaPipe? Figure 1 with a second landmark extractor (FAN).

FAN (2D-FAN of the face_alignment package, dlib-68 layout, own face detector) is run on
LipSyncTIMIT, and its 20 mouth points go through the same trajectory pipeline as LADDER:
    mouth points 48-67, centered on the midpoint of the corners 48 / 54 and divided by their
    distance; vertical coordinate; runs of detected frames; resampling to 25 fps; windows of 25
    frames, stride 5; sigma^(k) = std over time of the k-th difference.
No training and no calibration. With --mp_cache the MediaPipe numbers are printed next to it.

    pip install face-alignment
    python scripts/analysis/fan_check.py --root <LipSyncTimit_compression23> --mp_cache caches/lst

FAN landmarks are saved per video in --lm_dir, so a stopped run resumes.
Paper (CRF=23): FAN amplitude ratio 0.78-1.07, slope ratio 1.02-1.43 for all five generators.
"""

from __future__ import annotations

import os

# face_alignment >= 1.4 compiles the network with torch.compile, which needs Triton (not on
# Windows). Disable TorchDynamo before torch is imported.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import csv
import re

import numpy as np

from ladder.datasets import list_videos
from ladder.features import WINDOW, window_starts
from ladder.resample import in_band, resample_runs, resolve_fps, split_runs

from fig1_ladder_ratio import load_sigmas, table

MOUTH = list(range(48, 68))
L_CORNER, R_CORNER = 48, 54


def make_fan(device):
    import face_alignment
    lt = getattr(face_alignment.LandmarksType, "TWO_D", None) or getattr(face_alignment.LandmarksType, "_2D")
    return face_alignment.FaceAlignment(lt, device=device, flip_input=False)


def first_face(res):
    if res is None:
        return None
    if isinstance(res, list):
        if not res:
            return None
        res = res[0]
    res = np.asarray(res)
    return res[:68, :2] if res.ndim == 2 and res.shape[0] >= 68 else None


def fan_video(fa, path, batch, device):
    """-> {frame: (68, 2)}, total frames, container fps."""
    import cv2
    import torch
    cap = cv2.VideoCapture(path)
    cfps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    out, use_batch = {}, hasattr(fa, "get_landmarks_from_batch")
    for s in range(0, len(frames), batch):
        chunk, res = frames[s:s + batch], None
        if use_batch:
            try:
                t = torch.from_numpy(np.stack(chunk)).permute(0, 3, 1, 2).float().to(device)
                res = fa.get_landmarks_from_batch(t)
            except Exception:
                use_batch = False
        if res is None:
            res = [fa.get_landmarks_from_image(f) for f in chunk]
        for i, r in enumerate(res):
            lm = first_face(r)
            if lm is not None:
                out[s + i] = lm
    return out, len(frames), cfps


def mouth_y(lm68):
    c = (lm68[L_CORNER] + lm68[R_CORNER]) / 2
    w = np.linalg.norm(lm68[R_CORNER] - lm68[L_CORNER]) + 1e-6
    return ((lm68[MOUTH, 1] - c[1]) / w).astype(np.float32)


def sigmas(runs):
    out = []
    for run in runs:
        for st in window_starts(len(run)):
            y = run[st:st + WINDOW]
            out.append(np.stack([y.std(0)] + [np.diff(y, n=k, axis=0).std(0) for k in (1, 2, 3)]))
    return np.stack(out) if out else np.zeros((0, 4, len(MOUTH)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True, help="LipSyncTIMIT folder (one CRF)")
    ap.add_argument("--lm_dir", default="landmarks/fan_crf23")
    ap.add_argument("--mp_cache", default=None, help="LipSyncTIMIT caches for the MediaPipe side")
    ap.add_argument("--mp_cond", default="CRF23")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--csv", default="fan_check.csv")
    a = ap.parse_args()

    vids = list_videos(a.root, "lipsynctimit")
    os.makedirs(a.lm_dir, exist_ok=True)
    fa, sig, frames, detected = None, [], 0, 0
    for i, v in enumerate(vids, 1):
        path = os.path.join(a.root, v["rel"])
        cache = os.path.join(a.lm_dir, re.sub(r"[\\/:]", "__", v["rel"]) + ".npz")
        if os.path.exists(cache):
            z = np.load(cache)
            idx, lms, total, cfps = z["idx"], z["lms"], int(z["total"]), float(z["cfps"])
        else:
            fa = fa or make_fan(a.device)
            coords, total, cfps = fan_video(fa, path, a.batch, a.device)
            idx = np.array(sorted(coords), dtype=np.int32)
            lms = (np.stack([coords[k] for k in idx]).astype(np.float32) if len(idx)
                   else np.zeros((0, 68, 2), np.float32))
            np.savez_compressed(cache, idx=idx, lms=lms, total=total, cfps=cfps)
        frames += total
        detected += len(idx)
        fps, _ = resolve_fps(path, cfps)
        if fps is None or not in_band(fps) or len(idx) < WINDOW:
            continue
        y = np.stack([mouth_y(l) for l in lms])
        s = sigmas(resample_runs(split_runs(idx, y), fps))
        if len(s):
            sig.append((s, v["group"]))
        if i % 100 == 0 or i == len(vids):
            print(f"  {i}/{len(vids)}  face on {detected / max(frames, 1):.2%} of frames", flush=True)

    rows = []
    if a.mp_cache:
        rows += table(load_sigmas(a.mp_cache, a.mp_cond), f"MediaPipe {a.mp_cond}")
    rows += table(sig, "FAN")
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {a.csv}   (the question is the sign pattern: k=0 on both sides of 1, slope above 1)")


if __name__ == "__main__":
    main()
