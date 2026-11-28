"""Write splits/avlips_grouped.csv, the AVLips split grouped by source video and scene.

A fake, its source real video and the real clips of the same scene always fall into the same
partition. Two ways to make the file:

  (a) from the groups (match_sources.py) and the cache, with the same GroupShuffleSplit
      (seed 42, 15% test, 15% val) used for the paper:
        python scripts/export_split.py --groups avlips_groups.json --pairs avlips_pairs.csv \
            --cache caches/avlips_resample25.pkl
  (b) from the train / val / test lists stored by a pre-release training run:
        python scripts/export_split.py --from_results <..._grpscene_results.pkl> \
            --groups avlips_groups.json --pairs avlips_pairs.csv

Columns: video, label, group_id, split, source_video, match_method
    match_method: filename / thumbnail / none (fakes), real (real videos)
Paper: 4,975 / 976 / 1,030 videos; training split 2,221 real / 2,754 fake (checked by the script).
Fakes without a source: 630 of the 4,206 fakes on disk, 605 of the 3,880 fakes in the split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle

import numpy as np

from ladder.data import SPLIT_SEED, TEST_RATIO, VAL_RATIO, load_cache, norm_vid

PAPER = {"train": 4975, "val": 976, "test": 1030, "train_real": 2221, "train_fake": 2754}


def group_split(videos, gmap):
    from sklearn.model_selection import GroupShuffleSplit
    videos = sorted(videos)
    groups = np.array([gmap.get(v, v) for v in videos])
    vids = np.array(videos)
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=SPLIT_SEED)
    tv, te = next(gss.split(vids, groups=groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=VAL_RATIO / (1 - TEST_RATIO),
                             random_state=SPLIT_SEED)
    tr, va = next(gss2.split(vids[tv], groups=groups[tv]))
    return {**{v: "train" for v in vids[tv][tr]}, **{v: "val" for v in vids[tv][va]},
            **{v: "test" for v in vids[te]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--groups", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--from_results", default=None)
    ap.add_argument("--level", default="scene", choices=["scene", "pair"])
    ap.add_argument("--out", default="splits/avlips_grouped.csv")
    a = ap.parse_args()

    with open(a.groups, encoding="utf-8") as f:
        gmap = {norm_vid(k): v for k, v in json.load(f)[a.level].items()}
    with open(a.pairs, encoding="utf-8") as f:
        pairs = {norm_vid(r["fake"]): r for r in csv.DictReader(f)}

    if a.from_results:
        with open(a.from_results, "rb") as f:
            res = pickle.load(f)
        part = {norm_vid(v): k for k in ("train", "val", "test") for v in res[f"{k}_videos"]}
    elif a.cache:
        part = group_split({s["video"] for s in load_cache(a.cache)}, gmap)
    else:
        raise SystemExit("give --cache or --from_results")

    gid = {g: i for i, g in enumerate(sorted({gmap.get(v, v) for v in part}))}
    seen = {}                                     # a group must not cross partitions
    for v, p in part.items():
        g = gmap.get(v, v)
        if seen.setdefault(g, p) != p:
            raise SystemExit(f"group {g} crosses partitions ({seen[g]} / {p}); "
                             "the groups file does not match the split")

    rows = []
    for v in sorted(part):
        label = 0 if v.startswith("0_real/") else 1
        p = pairs.get(v, {})
        rows.append([v, label, gid[gmap.get(v, v)], part[v], p.get("source_real", ""),
                     "real" if label == 0 else {"same name": "filename"}.get(
                         p.get("how", "none"), p.get("how", "none"))])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "label", "group_id", "split", "source_video", "match_method"])
        w.writerows(rows)

    n = {k: sum(1 for r in rows if r[3] == k) for k in ("train", "val", "test")}
    n["train_real"] = sum(1 for r in rows if r[3] == "train" and r[1] == 0)
    n["train_fake"] = n["train"] - n["train_real"]
    n["no_source"] = sum(1 for r in rows if r[1] == 1 and r[5] == "none")
    print(f"-> {a.out}")
    for k, v in PAPER.items():
        print(f"  {k:<11}{n[k]:>6}   paper {v:>6}   {'ok' if n[k] == v else 'DIFFERENT'}")
    print(f"  fakes without a source in the split: {n['no_source']} "
          f"(paper: 605 of 3,880 in the split, 630 of 4,206 on disk)")


if __name__ == "__main__":
    main()
