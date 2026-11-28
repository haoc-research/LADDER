"""Step 4a: evaluate AVLips-trained checkpoints on LipSyncTIMIT (Tables 1, 3, 4).

    python scripts/eval_lipsynctimit.py --ckpt runs/ladder_gated_aug_shape192_s42 \
        runs/ladder_gated_aug_shape192_s1 runs/ladder_gated_aug_shape192_s22 \
        --lst_cache caches/lst --ablations --scores_csv results/lst_scores.csv
    # Table 4: caches of the degraded copies (scripts/make_corruptions.py + steps 1-2)
    python scripts/eval_lipsynctimit.py --ckpt runs/ladder_gated_aug_shape192_s42 \
        --lst_cache caches/lst_robust --csv results/lst_robust_auc.csv

Calibration (z(l), z(p)) comes from each checkpoint's AVLips training split, stored at training
time. No LipSyncTIMIT video is used for training, model selection or calibration.
Summarize with scripts/summarize_results.py.
"""

from __future__ import annotations

import argparse

from ladder.detector import Detector
from ladder.evaluation import (AUC_HEADER, SCORE_HEADER, append_csv, evaluate, load_lst,
                               print_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="checkpoint stems (without .pt)")
    ap.add_argument("--lst_cache", required=True, help="folder with <cond>_<gen>_resample25.pkl")
    ap.add_argument("--conds", nargs="*", default=None, help="e.g. CRF23 CRF40 (default: all)")
    ap.add_argument("--ablations", action="store_true", help="Table 3a / 3b scorers")
    ap.add_argument("--csv", default="results/lst_auc.csv")
    ap.add_argument("--scores_csv", default=None, help="per-video scores for recalibrate.py")
    a = ap.parse_args()

    targets = load_lst(a.lst_cache, a.conds)
    print(f"{len(targets)} (condition, generator) sets")
    for stem in a.ckpt:
        det = Detector.load(stem)
        print(f"\n{stem}  [{det.meta['arch']} {det.meta['feature']}, seed {det.meta.get('seed')}]")
        rows, scores = evaluate(det, stem, targets, a.ablations)
        append_csv(a.csv, AUC_HEADER, rows, last_float=True)
        if a.scores_csv:
            append_csv(a.scores_csv, SCORE_HEADER, scores)
        print_summary(rows)
    print(f"\n-> {a.csv}")


if __name__ == "__main__":
    main()
