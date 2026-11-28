"""Step 4b: evaluate on PolyGlotFake, per language (Table 2 and Sec. 5).

    # FakeAVCeleb-trained (Table 2)
    python scripts/eval_polyglotfake.py --ckpt runs/fac/ladder_gated_aug_shape192_s42_random \
        --pgf_cache caches/pgf_resample25.pkl --scores_csv results/pgf_scores.csv
    # AVLips-trained (the AVLips -> PolyGlotFake cell)
    python scripts/eval_polyglotfake.py --ckpt runs/ladder_gated_aug_shape192_s42 \
        --pgf_cache caches/pgf_resample25.pkl

The cache needs a 'lang' field per window (from a manifest with a lang column).
"""

from __future__ import annotations

import argparse

from ladder.detector import Detector
from ladder.evaluation import (AUC_HEADER, SCORE_HEADER, append_csv, evaluate, load_by_lang,
                               print_summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--pgf_cache", required=True)
    ap.add_argument("--cond", default="PGF")
    ap.add_argument("--csv", default="results/pgf_auc.csv")
    ap.add_argument("--scores_csv", default=None)
    a = ap.parse_args()

    targets = load_by_lang(a.pgf_cache, a.cond)
    print("languages: " + ", ".join(g for _, g in sorted(targets)))
    for stem in a.ckpt:
        det = Detector.load(stem)
        print(f"\n{stem}")
        rows, scores = evaluate(det, stem, targets)
        append_csv(a.csv, AUC_HEADER, rows, last_float=True)
        if a.scores_csv:
            append_csv(a.scores_csv, SCORE_HEADER, scores)
        print_summary(rows)
    print(f"\n-> {a.csv}")


if __name__ == "__main__":
    main()
