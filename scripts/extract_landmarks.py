"""Step 1: run MediaPipe on every frame and save the 64 normalized lip trajectories per video.

    python scripts/extract_landmarks.py --root <AVLips> --layout avlips --out landmarks/avlips
    python scripts/extract_landmarks.py --root <LipSyncTIMIT CRF=23 folder> --layout lipsynctimit \
        --out landmarks/lst_crf23
    python scripts/extract_landmarks.py --root <PolyGlotFake> --layout manifest \
        --manifest manifests/pgf.csv --out landmarks/pgf

One .npz per video (frame_idx, y, total_frames, container_fps). The frame rate used for
resampling is resolved later by build_cache.py. Finished videos are skipped, so a stopped run
resumes.
Landmarks are derived data: do not redistribute them for datasets whose license forbids it.
"""

from __future__ import annotations

import argparse
import re
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ladder.datasets import list_videos
from ladder.landmarks import FaceLandmarker, extract_video

_LM = None


def _init(task):
    global _LM
    _LM = FaceLandmarker(task)


def _work(job):
    src, dst = job
    try:
        frame_idx, y, total, cfps = extract_video(src, _LM)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, frame_idx=frame_idx, y=y, total_frames=total,
                            container_fps=cfps)
        return src, len(frame_idx), total, ""
    except Exception as e:                                  # keep going, report at the end
        return src, 0, 0, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--layout", required=True, choices=["avlips", "lipsynctimit", "manifest"])
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--only", default=None,
                    help="regex on the relative path, e.g. 'RealVideo|IP_LAP' for a subset")
    ap.add_argument("--out", required=True, help="output folder for the .npz files")
    ap.add_argument("--task", default="face_landmarker.task", help="MediaPipe model file")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    vids = list_videos(a.root, a.layout, a.manifest)
    if a.only:
        vids = [v for v in vids if re.search(a.only, v["rel"])]
    jobs = [(os.path.join(a.root, v["rel"]), os.path.join(a.out, v["rel"] + ".npz")) for v in vids]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    print(f"{len(jobs)} videos, {len(jobs) - len(todo)} already done")

    frames = detected = 0
    errors = []
    with ProcessPoolExecutor(a.workers, initializer=_init,
                             initargs=(a.task,)) as ex:
        for i, (src, det, tot, err) in enumerate(ex.map(_work, todo, chunksize=4), 1):
            frames += tot
            detected += det
            if err:
                errors.append((src, err))
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  face on {detected / max(frames, 1):.3%} of frames",
                      flush=True)
    if errors:
        print(f"{len(errors)} videos failed, e.g. {errors[:3]}", file=sys.stderr)


if __name__ == "__main__":
    main()
