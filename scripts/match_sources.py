"""Match every AVLips fake to its real source video and group near-duplicate real clips.

AVLips has no source metadata. A lip-sync fake keeps the background and the upper face of its
source, so we compare small grayscale thumbnails of the upper 60% of the frame (mean of 8 frames,
32x32). The source of a fake is the real video with the same file name when file names encode the
source, otherwise the best thumbnail match if it is similar enough and clearly better than the
second best. Real clips of the same scene (thumbnail similarity >= 0.98) form one group.

    python scripts/match_sources.py --root <AVLips> --cache caches/avlips_resample25.pkl

Outputs:
    avlips_pairs.csv    fake, source_real, how (filename / thumbnail / none), similarity, margin
    avlips_groups.json  {"pair": {video: group}, "scene": {video: group}}
    console             leakage of the random video-level split (with --cache)
Paper: 3,395 fakes matched by file name, 181 by thumbnail, 630 without a source.
Then run scripts/export_split.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ladder.data import load_cache, random_split
from ladder.datasets import list_videos


def thumbnail(path, n_frames=8, size=32, upper=0.6):
    """Mean of n_frames grayscale frames (upper part only), size x size, zero mean, unit norm."""
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    acc, got = None, 0
    for t in np.linspace(0.1, 0.9, n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * (total - 1)))
        ok, fr = cap.read()
        if not ok:
            continue
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        g = g[: max(int(g.shape[0] * upper), 1)]
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        acc = g if acc is None else acc + g
        got += 1
    cap.release()
    if not got:
        return None
    v = (acc / got).ravel()
    v -= v.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def build_thumbs(root, out, workers):
    vids = [v["rel"] for v in list_videos(root, "avlips")]
    print(f"reading {len(vids)} videos ...")
    keys, vecs = [], []
    with ThreadPoolExecutor(workers) as ex:
        for k, v in zip(vids, ex.map(lambda r: thumbnail(os.path.join(root, r)), vids)):
            if v is not None:
                keys.append(k)
                vecs.append(v)
    np.savez_compressed(out, keys=np.array(keys), vecs=np.stack(vecs).astype(np.float32))
    print(f"thumbnails of {len(keys)} videos -> {out}")


def q(x, ps=(5, 50, 95)):
    return "  ".join(f"p{p}={np.percentile(x, p):.3f}" for p in ps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--cache", default=None, help="to report the leakage of the random split")
    ap.add_argument("--thumbs", default="avlips_thumbs.npz")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--thr", type=float, default=None, help="default: random p99.9 + 0.05")
    ap.add_argument("--scene_thr", type=float, default=0.98)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--pairs_out", default="avlips_pairs.csv")
    ap.add_argument("--groups_out", default="avlips_groups.json")
    a = ap.parse_args()

    if not os.path.exists(a.thumbs):
        build_thumbs(a.root, a.thumbs, a.workers)
    z = np.load(a.thumbs)
    keys, vecs = [str(k) for k in z["keys"]], z["vecs"]
    ri = [i for i, k in enumerate(keys) if k.startswith("0_real/")]
    fi = [i for i, k in enumerate(keys) if k.startswith("1_fake/")]
    rk, fk = [keys[i] for i in ri], [keys[i] for i in fi]
    R, F = vecs[ri], vecs[fi]

    S = F @ R.T                                   # cosine similarity (n_fake, n_real)
    order = np.argsort(-S, axis=1)
    best, second = order[:, 0], order[:, 1]
    s1 = S[np.arange(len(fk)), best]
    marg = s1 - S[np.arange(len(fk)), second]
    rng = np.random.default_rng(0)                # random pairs = "different source" baseline
    ii, jj = rng.integers(0, len(fk), 50000), rng.integers(0, len(rk), 50000)
    keep = jj != best[ii]
    rand = S[ii[keep], jj[keep]]
    thr = a.thr if a.thr is not None else float(
        min(max(np.percentile(rand, 99.9) + 0.05, 0.80), 0.98))
    ok = (s1 >= thr) & (marg >= a.margin)
    print(f"best match {q(s1)} | random pairs {q(rand, (50, 99, 99.9))} | threshold {thr:.3f}")

    stem_r = {os.path.basename(k): j for j, k in enumerate(rk)}
    same = [(i, stem_r[os.path.basename(k)]) for i, k in enumerate(fk)
            if os.path.basename(k) in stem_r]
    use_name = bool(same) and np.mean([best[i] == j for i, j in same]) >= 0.5
    if not use_name:
        print("file names do not encode the source; using thumbnail matches only")
        stem_r = {}

    src, how = {}, {}
    for i, k in enumerate(fk):
        b = os.path.basename(k)
        if b in stem_r:
            src[k], how[k] = rk[stem_r[b]], "filename"
        elif ok[i]:
            src[k], how[k] = rk[best[i]], "thumbnail"
        else:
            how[k] = "none"
    print(f"source of each fake: {dict(Counter(how.values()))}")

    # scene clusters among real videos (union-find over similarity >= scene_thr)
    parent = list(range(len(rk)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ia, ib = np.where(np.triu(R @ R.T >= a.scene_thr, k=1))
    for x, y in zip(ia, ib):
        parent[find(x)] = find(y)
    scene = {rk[j]: f"scene{find(j)}" for j in range(len(rk))}

    pair_group = {v: v for v in keys}
    pair_group.update(src)                        # a fake belongs to its source real
    scene_group = {v: scene.get(pair_group[v], pair_group[v]) for v in keys}

    with open(a.pairs_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fake", "source_real", "how", "best_thumb_real", "sim", "margin"])
        for i, k in enumerate(fk):
            w.writerow([k, src.get(k, ""), how[k], rk[best[i]], f"{s1[i]:.4f}", f"{marg[i]:.4f}"])
    with open(a.groups_out, "w", encoding="utf-8") as f:
        json.dump({"pair": pair_group, "scene": scene_group}, f)
    print(f"-> {a.pairs_out}, {a.groups_out}")

    if a.cache:                                   # leakage of the random split
        vlabel = {s["video"]: s["label"] for s in load_cache(a.cache)}
        tr, va, te = random_split(vlabel)
        part = {**{v: "train" for v in tr}, **{v: "val" for v in va}, **{v: "test" for v in te}}
        for name, grp in (("pair", pair_group), ("scene", scene_group)):
            members = defaultdict(list)
            for v in part:
                members[grp.get(v, v)].append(v)
            leak = [v for v in te if any(part[m] == "train" for m in members[grp.get(v, v)]
                                         if m != v)]
            print(f"random split, {name} level: {len(leak)}/{len(te)} test videos "
                  f"({len(leak) / len(te):.1%}) have a group member in train")
        print("paper: 66.6% (pair level), 73.2% (scene level)")


if __name__ == "__main__":
    main()
