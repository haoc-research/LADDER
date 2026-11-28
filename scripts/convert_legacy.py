"""Convert checkpoints of the pre-release training script to the release format and calibrate them.

Old files: <stem>.pth, <stem>_scaler.pkl, <stem>_results.pkl (train / val / test video lists).
New files: <out_dir>/<new stem>.pt and .json, ready for the evaluation scripts.

    python scripts/convert_legacy.py --cache caches/avlips_resample25.pkl \
        --legacy old/gated_aug_v5_shape192_resample25_s42_grpscene --out_dir runs

Calibration uses the training and validation lists stored in <stem>_results.pkl, so the
converted model gives the same l, p and S as the paper's evaluation script.
"""

from __future__ import annotations

import argparse
import os
import pickle
import re

from ladder.data import load_cache
from ladder.detector import Detector, calibrate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--legacy", nargs="+", required=True, help="old stems (without .pth)")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out_dir", default="runs")
    a = ap.parse_args()

    samples = load_cache(a.cache)
    os.makedirs(a.out_dir, exist_ok=True)
    for old in a.legacy:
        det = Detector.from_legacy(old)
        with open(f"{old}_results.pkl", "rb") as f:
            res = pickle.load(f)
        tr, va = set(res["train_videos"]), set(res["val_videos"])
        grouped = bool(re.search(r"_grp\w+$", old))
        det.meta.update(split="grouped" if grouped else "random",
                        metrics={"test_video_auc": res.get("test_vid_auc"),
                                 "best_val_video_auc": res.get("best_val_vid_auc")})
        calibrate(det, [s for s in samples if s["video"] in tr],
                  [s for s in samples if s["video"] in va])
        m = det.meta
        new = (f"ladder_{m['arch']}_{m['feature']}{'_anchor' if det.anchor else ''}"
               f"_s{m.get('seed')}{'' if grouped else '_random'}")
        det.save(os.path.join(a.out_dir, new))
        print(f"{old} -> {os.path.join(a.out_dir, new)}")


if __name__ == "__main__":
    main()
