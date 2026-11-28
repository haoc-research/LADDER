"""Xception / MesoInception4 baselines under the LADDER protocol (Table 1 "same protocol", Table 4).

Trained on AVLips with exactly the same grouped split as LADDER (splits/avlips_grouped.csv) and
the same seeds (42, 1, 22); epoch selected by video-level AUC on the validation split. Video score
= mean frame probability.

    # train (one run per architecture and seed)
    python baselines/train_xception_meso.py train --arch xception --root <AVLips> --seed 42 \
        --proto deploy.prototxt --caffemodel res10_300x300_ssd_iter_140000.caffemodel
    # LipSyncTIMIT, original sets and degraded copies (one folder per condition)
    python baselines/train_xception_meso.py eval --arch xception --ckpt runs/baselines/xception_s42.pt \
        --cond CRF23=<LipSyncTimit_compression23> CRF40=<LipSyncTimit_compression40> \
        --robust_root data/lst_robust --proto ... --caffemodel ...
    # mean over generators and seeds
    python baselines/train_xception_meso.py summary --csv results/baseline_lst.csv

Frame caches (face crops) are written next to the checkpoints; they are derived data and must not
be redistributed. Both architectures use the training normalization at test time (/255; Xception
also ImageNet mean/std).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frames import FaceCropper, cached, extract 
from models import ARCH, to_tensor  

from ladder.data import norm_vid, read_split_csv  
from ladder.datasets import LST_GENERATORS, LST_UNSEEN, list_videos 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Frames(torch.utils.data.Dataset):
    def __init__(self, samples, imagenet):
        self.s, self.imagenet = samples, imagenet

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        s = self.s[i]
        return to_tensor(s["img"][None], self.imagenet)[0], torch.tensor(float(s["label"])), s["video"]


def collate(b):
    return torch.stack([x[0] for x in b]), torch.stack([x[1] for x in b]), [x[2] for x in b]


@torch.no_grad()
def probs(model, samples, imagenet, bs=128):
    model.eval()
    out = []
    for i in range(0, len(samples), bs):
        x = to_tensor(np.stack([s["img"] for s in samples[i:i + bs]]), imagenet).to(DEVICE)
        out.append(torch.sigmoid(model(x).reshape(len(x))).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def frame_video_auc(samples, p):
    acc, lab = defaultdict(list), {}
    for s, q in zip(samples, p):
        acc[s["video"]].append(float(q))
        lab[s["video"]] = int(s["label"])
    v = list(acc)
    y = [int(s["label"]) for s in samples]
    return (roc_auc_score(y, p), roc_auc_score([lab[k] for k in v], [np.mean(acc[k]) for k in v]), len(v))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


# -- train -----------------------------------------------------------
def train(a):
    seed_all(a.seed)
    cfg = ARCH[a.arch]
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"{a.arch}_s{a.seed}.pt")
    cropper = FaceCropper(a.proto, a.caffemodel, cfg["size"])
    jobs = [(os.path.join(a.root, v["rel"]), v["label"], v["rel"]) for v in list_videos(a.root, "avlips")]
    samples = cached(os.path.join(a.out_dir, f"frames_{a.arch}_avlips.pkl"),
                     lambda: extract(cropper, jobs, a.workers))
    part = read_split_csv(a.split_csv)
    sel = defaultdict(list)
    for s in samples:
        p = part.get(norm_vid(s["video"]))
        if p:
            sel[p].append(s)
    for k in ("train", "val", "test"):
        print(f"  {k}: {len({s['video'] for s in sel[k]})} videos, {len(sel[k])} frames")

    kw = dict(batch_size=cfg["batch"], num_workers=0, collate_fn=collate)
    dl_tr = torch.utils.data.DataLoader(Frames(sel["train"], cfg["imagenet"]), shuffle=True, **kw)
    model = cfg["build"]().to(DEVICE)
    n_pos = sum(s["label"] == 1 for s in sel["train"])
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(sel["train"]) - n_pos) / n_pos]).to(DEVICE))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["eta_min"])

    best, best_ep, bad = 0.0, 0, 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        tot = 0.0
        for x, y, _ in dl_tr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x).reshape(len(y)), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(y)
        vf, vv, _ = frame_video_auc(sel["val"], probs(model, sel["val"], cfg["imagenet"]))
        sch.step()
        mark = ""
        if vv > best:
            best, best_ep, bad, mark = vv, ep, 0, " *"
            torch.save({"state_dict": model.state_dict(), "arch": a.arch, "seed": a.seed,
                        "epoch": ep, "val_video_auc": vv}, out)
        else:
            bad += 1
        print(f"  ep {ep:3d}  loss {tot / len(sel['train']):.4f}  val frame {vf:.4f}  video {vv:.4f}{mark}",
              flush=True)
        if bad >= cfg["patience"]:
            print(f"early stopping at epoch {ep}")
            break
    model.load_state_dict(torch.load(out, map_location=DEVICE, weights_only=True)["state_dict"])
    tf, tv, n = frame_video_auc(sel["test"], probs(model, sel["test"], cfg["imagenet"]))
    print(f"best epoch {best_ep} (val {best:.4f}); AVLips test video AUC {tv:.4f} on {n} videos -> {out}")


# -- eval on LipSyncTIMIT --------------------------------------------
def evaluate(a):
    cfg = ARCH[a.arch]
    try:
        ck = torch.load(a.ckpt, map_location=DEVICE, weights_only=True)
    except Exception:          # checkpoints of the pre-release scripts (trusted local files)
        ck = torch.load(a.ckpt, map_location=DEVICE, weights_only=False)
    model = cfg["build"]().to(DEVICE)
    model.load_state_dict(ck.get("state_dict") or ck["model_state"])
    tag = a.tag or os.path.splitext(os.path.basename(a.ckpt))[0]
    cropper = FaceCropper(a.proto, a.caffemodel, cfg["size"])
    conds = {}
    if a.robust_root:
        conds.update({d: os.path.join(a.robust_root, d) for d in sorted(os.listdir(a.robust_root))
                      if os.path.isdir(os.path.join(a.robust_root, d))})
    for item in a.cond:
        k, _, v = item.partition("=")
        conds[k] = v
    done = set()
    if os.path.exists(a.csv):
        with open(a.csv, encoding="utf-8") as f:
            done = {(r["tag"], r["cond"]) for r in csv.DictReader(f)}
    new = not os.path.exists(a.csv)
    os.makedirs(os.path.dirname(os.path.abspath(a.csv)), exist_ok=True)
    with open(a.csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["tag", "cond", "group", "auc", "n_videos"])
        for c, root in conds.items():
            if (tag, c) in done:
                print(f"[{c}] already in {a.csv}")
                continue
            vids = list_videos(root, "lipsynctimit")
            fr = lambda g: extract(cropper, [(os.path.join(root, v["rel"]), v["label"],
                                              ("real/" if v["label"] == 0 else "fake/") + os.path.basename(v["rel"]))
                                             for v in vids if v["group"] == g], a.workers)
            real = fr("real")
            pr = probs(model, real, cfg["imagenet"])
            row = {}
            for g in LST_GENERATORS:
                fake = fr(g)
                if not fake:
                    continue
                _, auc, n = frame_video_auc(real + fake, np.concatenate([pr, probs(model, fake, cfg["imagenet"])]))
                row[g] = auc
                w.writerow([tag, c, g, f"{auc:.6f}", n])
            f.flush()
            print(f"[{c}] " + "  ".join(f"{g} {v:.4f}" for g, v in row.items())
                  + f"  mean {np.mean(list(row.values())):.4f}")


def summary(a):
    D = defaultdict(dict)
    with open(a.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            D[(r["tag"], r["cond"])][r["group"]] = float(r["auc"])
    by = defaultdict(lambda: defaultdict(list))        # (model, cond) -> group -> per seed
    for (tag, cond), g in D.items():
        name = re.sub(r"_s\d+$", "", tag)
        for k, v in g.items():
            by[(name, cond)][k].append(v)
    print(f"{'model':<12}{'cond':<12}" + "".join(f"{g[:9]:>10}" for g in LST_GENERATORS)
          + f"{'Mean':>9}{'Unseen':>9}{'seeds':>7}")
    for (name, cond), g in sorted(by.items()):
        m = {k: np.mean(v) for k, v in g.items()}
        print(f"{name:<12}{cond:<12}" + "".join(f"{m.get(k, float('nan')):>10.4f}" for k in LST_GENERATORS)
              + f"{np.mean([m[k] for k in LST_GENERATORS if k in m]):>9.4f}"
              + f"{np.mean([m[k] for k in LST_UNSEEN if k in m]):>9.4f}"
              + f"{max(len(v) for v in g.values()):>7}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "eval"):
        p = sub.add_parser(name)
        p.add_argument("--arch", required=True, choices=sorted(ARCH))
        p.add_argument("--proto", default="deploy.prototxt")
        p.add_argument("--caffemodel", default="res10_300x300_ssd_iter_140000.caffemodel")
        p.add_argument("--workers", type=int, default=8)
    t = sub.choices["train"]
    t.add_argument("--root", required=True, help="AVLips folder with 0_real/ and 1_fake/")
    t.add_argument("--split_csv", default="splits/avlips_grouped.csv")
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--out_dir", default="runs/baselines")
    e = sub.choices["eval"]
    e.add_argument("--ckpt", required=True)
    e.add_argument("--tag", default=None, help="name in the csv (default: checkpoint name)")
    e.add_argument("--cond", nargs="*", default=[], help="name=folder")
    e.add_argument("--robust_root", default=None)
    e.add_argument("--csv", default="results/baseline_lst.csv")
    s = sub.add_parser("summary")
    s.add_argument("--csv", default="results/baseline_lst.csv")
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "summary": summary}[a.cmd](a)


if __name__ == "__main__":
    main()
