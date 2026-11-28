"""Step 5: thresholds across domains and recalibration with unlabeled real videos (Sec. 6, Table 5).

    python scripts/recalibrate.py --scores_csv results/lst_scores.csv \
        --ckpt runs/ladder_gated_aug_shape192_s42 runs/ladder_gated_aug_shape192_s1 \
               runs/ladder_gated_aug_shape192_s22 --n 10 20 50

1. Direct transfer: the threshold is set on the real AVLips validation videos at a nominal FPR
   (1 / 5 / 10%) and applied unchanged to the target domain. We report the actual FPR and TPR.
2. Recalibration: the threshold is stored as k standard deviations above the real validation
   mean. On the target domain, N unlabeled real videos give a new mean and standard deviation;
   the remaining real videos and all fakes are used for evaluation. Each N is drawn 20 times.
   No fake video and no label from the target domain are needed.
Numbers are computed per checkpoint (per seed) and then averaged.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict, defaultdict

import numpy as np

from ladder.fusion import FPR_LEVELS, rates, recalibrate


def load_scores(path, stems):
    """-> {(stem, cond, group, scorer): OrderedDict(video -> (score, label))}, file order kept."""
    out = defaultdict(OrderedDict)
    want = {s.replace("\\", "/").split("/")[-1] for s in stems}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["stem"] in want:
                out[(r["stem"], r["cond"], r["group"], r["scorer"])][r["video"]] = (
                    float(r["score"]), int(r["label"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--scores_csv", required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--scorers", nargs="+", default=["l", "S"])
    ap.add_argument("--n", nargs="+", type=int, default=[10, 20, 50])
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    calib = {}
    for stem in a.ckpt:
        with open(f"{stem}.json", encoding="utf-8") as f:
            calib[stem.replace("\\", "/").split("/")[-1]] = json.load(f)["calibration"]["val"]
    stems = list(calib)
    S = load_scores(a.scores_csv, a.ckpt)
    keys = sorted({(c, g) for (_, c, g, _) in S})
    if not keys:
        raise SystemExit("no scores for these checkpoints in the csv")

    def split(stem, key, sc):
        d = S.get((stem, key[0], key[1], sc))
        if not d:
            return None, None
        real = np.array([v[0] for v in d.values() if v[1] == 0])
        fake = np.array([v[0] for v in d.values() if v[1] == 1])
        return real, fake

    # -- direct transfer --
    for sc in a.scorers:
        print(f"\n== scorer {sc}: threshold from real AVLips validation videos, applied unchanged ==")
        print(f"{'cond / group':<28}" + "".join(f"{'TPR@' + str(int(f * 100)) + '%':>9}{'FPR':>7}"
                                                  for f in FPR_LEVELS) + f"{'real mean':>11}")
        for key in keys:
            acc = defaultdict(list)
            for stem in stems:
                real, fake = split(stem, key, sc)
                if real is None or not len(real) or not len(fake):
                    continue
                acc["mu"].append(real.mean())
                for f in FPR_LEVELS:
                    fp, tp = rates(real, fake, calib[stem][sc]["tau"][str(f)])
                    acc[f"fpr{f}"].append(fp)
                    acc[f"tpr{f}"].append(tp)
            if acc:
                print(f"{key[0] + ' / ' + key[1]:<28}" + "".join(
                    f"{np.mean(acc[f'tpr{f}']):>9.3f}{np.mean(acc[f'fpr{f}']):>7.3f}"
                    for f in FPR_LEVELS) + f"{np.mean(acc['mu']):>11.2f}")

    # -- recalibration (one generator shared by all cells, in this loop order) --
    rng = np.random.default_rng(a.seed)
    for sc in a.scorers:
        print(f"\n== scorer {sc}: recalibrated with N unlabeled real target videos "
              f"(nominal FPR 1%; cells: FPR +- s.d. / TPR) ==")
        print(f"{'cond / group':<28}{'direct':>8}" + "".join(f"{'N=' + str(n):>20}" for n in a.n))
        for key in keys:
            direct = []
            for stem in stems:
                real, fake = split(stem, key, sc)
                if real is not None and len(real) and len(fake):
                    direct.append(rates(real, fake, calib[stem][sc]["tau"]["0.01"])[0])
            cells = []
            for n in a.n:
                res = []
                for stem in stems:
                    real, fake = split(stem, key, sc)
                    if real is None or len(real) < n + 10 or not len(fake):
                        continue
                    res.append(recalibrate(real, fake, calib[stem][sc]["k"]["0.01"], n,
                                           a.repeats, rng))
                if res:
                    r = np.concatenate(res)
                    cells.append(f"{r[:, 0].mean():>9.3f}+-{r[:, 0].std():.3f}/{r[:, 1].mean():.2f}")
                else:
                    cells.append(f"{'--':>20}")
            if direct:
                print(f"{key[0] + ' / ' + key[1]:<28}{np.mean(direct):>8.3f}"
                      + "".join(f"{c:>20}" for c in cells))


if __name__ == "__main__":
    main()
