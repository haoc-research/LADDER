"""Window caches, data splits and video-level metrics.

A cache is a pickled list of windows. Each window is a dict:
    seq (25, 256) float32, region (8,) float32, stat (256,) float32,
    label (0 real / 1 fake), video (relative path, e.g. "0_real/123.mp4"),
    optional: group (e.g. generator name), lang (PolyGlotFake language)
Caches are derived data: do not redistribute caches of datasets whose license forbids it.
"""

from __future__ import annotations

import csv
import os
import pickle
from collections import defaultdict

import numpy as np

SPLIT_SEED = 42
TEST_RATIO = VAL_RATIO = 0.15


# -- caches ----------------------------------------------------------
def load_cache(path: str) -> list[dict]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "samples" in data:
        data = data["samples"]
    return data


def save_cache(samples: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(samples, f, protocol=pickle.HIGHEST_PROTOCOL)


def region_of(s: dict) -> np.ndarray:
    return s["region"] if "region" in s else s["reg"]


def pack(samples: list[dict]):
    """-> (seq, region, stat, label, video) arrays."""
    return (np.stack([s["seq"] for s in samples]).astype(np.float32),
            np.stack([region_of(s) for s in samples]).astype(np.float32),
            np.stack([s["stat"] for s in samples]).astype(np.float32),
            np.array([s["label"] for s in samples], dtype=np.float32),
            [s["video"] for s in samples])


def norm_vid(v: str) -> str:
    """'C:/x/AVLips/0_real/12.mp4' or '0_real\\12.mp4' -> '0_real/12.mp4'."""
    return "/".join(str(v).replace("\\", "/").split("/")[-2:])


# -- splits ----------------------------------------------------------
def read_split_csv(path: str) -> dict:
    """splits/avlips_grouped.csv -> {video: split}."""
    with open(path, encoding="utf-8") as f:
        return {r["video"]: r["split"] for r in csv.DictReader(f)}


def random_split(vlabel: dict):
    """The video-level stratified 70/15/15 split (the original protocol, supplementary)."""
    from sklearn.model_selection import train_test_split
    videos = sorted(vlabel)
    tv, test_v = train_test_split(videos, test_size=TEST_RATIO,
                                  stratify=[vlabel[v] for v in videos], random_state=SPLIT_SEED)
    train_v, val_v = train_test_split(tv, test_size=VAL_RATIO / (1 - TEST_RATIO),
                                      stratify=[vlabel[v] for v in tv], random_state=SPLIT_SEED)
    return train_v, val_v, test_v


def make_split(vlabel: dict, split_csv: str | None):
    """-> (train, val, test) video lists. split_csv=None gives the random split."""
    if not split_csv:
        return random_split(vlabel)
    part = read_split_csv(split_csv)
    missing = [v for v in vlabel if v not in part]
    if missing:
        raise SystemExit(f"{len(missing)} cache videos are not in {split_csv}, e.g. {missing[:3]}. "
                         "The cache and the split file must come from the same video list.")
    out = {"train": [], "val": [], "test": []}
    for v in sorted(vlabel):
        out[part[v]].append(v)
    return out["train"], out["val"], out["test"]


# -- video-level scores and metrics ----------------------------------
def by_video(score, label, video) -> dict:
    """Window scores -> {video: (mean score, label)}."""
    acc = defaultdict(lambda: [0.0, 0, 0])
    for s, l, v in zip(score, label, video):
        a = acc[v]
        a[0] += float(s)
        a[1] += 1
        a[2] = int(l)
    return {v: (a[0] / a[1], a[2]) for v, a in acc.items()}


def video_arrays(score, label, video):
    d = by_video(score, label, video)
    keys = list(d)
    return (np.array([d[k][0] for k in keys]), np.array([d[k][1] for k in keys]), keys)


def video_auc(score, label, video) -> float:
    from sklearn.metrics import roc_auc_score
    s, y, _ = video_arrays(score, label, video)
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def video_ap_eer(score, label, video):
    from sklearn.metrics import average_precision_score, roc_curve
    s, y, _ = video_arrays(score, label, video)
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float(average_precision_score(y, s)), float((fpr[i] + 1 - tpr[i]) / 2)
