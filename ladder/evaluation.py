"""Cross-domain evaluation shared by scripts/eval_lipsynctimit.py and scripts/eval_polyglotfake.py.

Output 1, long-format AUC table (one row per checkpoint, condition, scorer and group):
    stem, split, seed, arch, feature, prior, indomain_auc, cond, scorer, group, value
    scorer: l, p, S (+ "|AP", "|EER"), and with --ablations p_dir:<d>, S_dir:<d>, S_w<w>,
    indomain_dir:<d> (cond AVLips-train, Table 3b)
Output 2 (optional), per-video scores for scripts/recalibrate.py:
    stem, cond, group, video, label, scorer, score
"""

from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import numpy as np

from .data import load_cache, pack, video_ap_eer, video_arrays, video_auc
from .detector import Detector

SUFFIX = "_resample25.pkl"


def load_lst(cache_dir: str, conds=None) -> dict:
    """{(cond, generator): samples} from <cond>_<generator>_resample25.pkl files."""
    out = {}
    for p in sorted(glob.glob(os.path.join(cache_dir, "*" + SUFFIX))):
        cond, _, gen = os.path.basename(p)[: -len(SUFFIX)].partition("_")
        if gen and (not conds or cond in conds):
            out[(cond, gen)] = load_cache(p)
    if not out:
        raise SystemExit(f"no *{SUFFIX} caches in {cache_dir}")
    return out


def load_by_lang(path: str, cond: str = "PGF") -> dict:
    """{(cond, language): samples} from one cache with a 'lang' field."""
    by = defaultdict(list)
    for s in load_cache(path):
        by[s.get("lang", "all")].append(s)
    return {(cond, k): v for k, v in by.items()}


def evaluate(det: Detector, stem: str, targets: dict, ablations: bool = False):
    """-> (auc_rows, score_rows)."""
    m = det.meta
    base = [os.path.basename(stem), m.get("split", "?"), m.get("seed", "?"), m["arch"],
            m["feature"], "anchor" if det.anchor else "none",
            f"{m.get('metrics', {}).get('test_video_auc', float('nan')):.4f}"]
    rows, scores = [], []
    if ablations and det.calib:
        for d, v in det.calib["indomain_auc"].items():
            rows.append(base + ["AVLips-train", f"indomain_dir:{d}", "all", v])
    for (cond, grp), samples in sorted(targets.items()):
        P = pack(samples)
        sc = det.scores(P, ablations=ablations)
        for k, v in sc.items():
            rows.append(base + [cond, k, grp, video_auc(v, P[3], P[4])])
            if k in ("l", "p", "S"):
                ap, eer = video_ap_eer(v, P[3], P[4])
                rows.append(base + [cond, f"{k}|AP", grp, ap])
                rows.append(base + [cond, f"{k}|EER", grp, eer])
                s, y, vids = video_arrays(v, P[3], P[4])
                scores += [[base[0], cond, grp, vid, int(lab), k, f"{x:.6f}"]
                           for vid, lab, x in zip(vids, y, s)]
    return rows, scores


AUC_HEADER = ["stem", "split", "seed", "arch", "feature", "prior", "indomain_auc",
              "cond", "scorer", "group", "value"]
SCORE_HEADER = ["stem", "cond", "group", "video", "label", "scorer", "score"]


def append_csv(path: str, header: list, rows: list, last_float: bool = False) -> None:
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        for r in rows:
            w.writerow(r[:-1] + [f"{r[-1]:.4f}"] if last_float else r)


def print_summary(rows: list) -> None:
    show = defaultdict(dict)
    for r in rows:
        if r[8] in ("l", "p", "S"):
            show[(r[7], r[8])][r[9]] = r[10]
    for cond in sorted({c for c, _ in show}):
        print(f"\n  {cond}")
        for k in ("l", "p", "S"):
            if (cond, k) in show:
                d = show[(cond, k)]
                print(f"    {k:<2}" + "  ".join(f"{g[:10]} {v:.4f}" for g, v in sorted(d.items()))
                      + f"   mean {np.nanmean(list(d.values())):.4f}")
