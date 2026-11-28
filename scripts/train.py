"""Step 3: train the LADDER detector on AVLips (or FakeAVCeleb) and calibrate it.

Paper setting (defaults): gated_aug, shape192 features, 25 fps cache, grouped AVLips split,
seeds 42 / 1 / 22.

    python scripts/train.py --cache caches/avlips_resample25.pkl --seed 42
    python scripts/train.py --cache caches/avlips_resample25.pkl --seed 1
    python scripts/train.py --cache caches/avlips_resample25.pkl --seed 22

Other configurations (Sec. 3.3 and Table 3c):
    --model {cnn264,cnnstat,gated,gated_aug,mlp256}  --feature {sigma256,shape192,shape192_mag64}
    --anchor                    learned non-negative weight on the prior score
    --split random              the video-level random split of the supplementary material
    --split_csv none --split random   for FakeAVCeleb (no grouped split)

Writes <out_dir>/<stem>.pt and <stem>.json (normalization, calibration, metrics).
The data split does not depend on --seed, so all seeds and variants see the same test videos.
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ladder.data import load_cache, make_split, region_of, video_arrays
from ladder.detector import Detector, calibrate
from ladder.features import FEATURE_MODES, STAT_DIM, transform_stat
from ladder.model import MODELS, augment_seq, build_model, n_params
from ladder.prior import PriorScorer

EPOCHS, PATIENCE, BATCH_SIZE, LR, WEIGHT_DECAY = 60, 30, 512, 1e-3, 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class WindowDataset(Dataset):
    def __init__(self, samples, stats, norm, prior, augment=False, aug_scale=(0.85, 1.15)):
        seqs = np.stack([s["seq"] for s in samples])
        regs = np.stack([region_of(s) for s in samples])
        self.seqs = torch.tensor((seqs - norm["seq_mean"]) / (norm["seq_std"] + 1e-6),
                                 dtype=torch.float32)
        self.regs = torch.tensor((regs - norm["reg_mean"]) / (norm["reg_std"] + 1e-6),
                                 dtype=torch.float32)
        self.stats = torch.tensor((stats - norm["stat_mean"]) / (norm["stat_std"] + 1e-6),
                                  dtype=torch.float32)
        self.lbls = torch.tensor([s["label"] for s in samples], dtype=torch.float32)
        self.priors = torch.tensor(prior, dtype=torch.float32)
        self.videos = [s["video"] for s in samples]
        self.augment, self.aug_scale = augment, aug_scale

    def __len__(self):
        return len(self.lbls)

    def __getitem__(self, i):
        seq = augment_seq(self.seqs[i], self.aug_scale) if self.augment else self.seqs[i]
        return seq, self.regs[i], self.stats[i], self.priors[i], self.lbls[i], self.videos[i]


def collate(b):
    return tuple(torch.stack([x[j] for x in b]) for j in range(5)) + ([x[5] for x in b],)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split_csv", default="splits/avlips_grouped.csv",
                    help="video -> train/val/test; 'none' with --split random")
    ap.add_argument("--split", default="csv", choices=["csv", "random"])
    ap.add_argument("--model", default="gated_aug", choices=sorted(MODELS))
    ap.add_argument("--feature", default="shape192", choices=FEATURE_MODES)
    ap.add_argument("--anchor", action="store_true")
    ap.add_argument("--aug_scale", nargs=2, type=float, default=[0.85, 1.15])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="runs")
    ap.add_argument("--tag", default="", help="extra suffix for the file names")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)

    split_name = "random" if a.split == "random" else "grouped"
    stem = (f"ladder_{a.model}_{a.feature}{'_anchor' if a.anchor else ''}"
            f"{'' if a.aug_scale == [0.85, 1.15] else f'_aug{a.aug_scale[0]:g}-{a.aug_scale[1]:g}'}"
            f"_s{a.seed}{'' if split_name == 'grouped' else '_random'}{a.tag}")
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, stem)
    print(f"device {DEVICE} | {stem}")

    samples = load_cache(a.cache)
    raw_stat = np.stack([s["stat"] for s in samples])
    stats_all = transform_stat(raw_stat, a.feature)
    stat_dim = STAT_DIM[a.feature]
    print(f"{len(samples)} windows; stat {raw_stat.shape[1]} -> {stat_dim} ({a.feature})")

    vlabel = {s["video"]: s["label"] for s in samples}
    tr_v, va_v, te_v = make_split(vlabel, None if a.split == "random" else a.split_csv)
    sets = {"train": set(tr_v), "val": set(va_v), "test": set(te_v)}
    for k, v in sets.items():
        n_real = sum(1 for x in v if vlabel[x] == 0)
        print(f"  {k}: {len(v)} videos (real {n_real} / fake {len(v) - n_real})")
    idx = {k: [i for i, s in enumerate(samples) if s["video"] in v] for k, v in sets.items()}

    tr = idx["train"]
    seq_tr = np.stack([samples[i]["seq"] for i in tr])
    reg_tr = np.stack([region_of(samples[i]) for i in tr])
    norm = {"seq_mean": seq_tr.mean((0, 1)), "seq_std": seq_tr.std((0, 1)),
            "reg_mean": reg_tr.mean(0), "reg_std": reg_tr.std(0),
            "stat_mean": stats_all[tr].mean(0), "stat_std": stats_all[tr].std(0)}
    del seq_tr, reg_tr

    # prior score input of the anchor variant, standardized on real training windows
    tr_real = [i for i in tr if samples[i]["label"] == 0]
    anchor_prior = PriorScorer("all192").fit(raw_stat[tr_real])
    prior_all = anchor_prior(raw_stat).astype(np.float32)

    do_aug = MODELS[a.model][1]
    ds = {k: WindowDataset([samples[i] for i in v], stats_all[v], norm, prior_all[v],
                           augment=(do_aug and k == "train"), aug_scale=tuple(a.aug_scale))
          for k, v in idx.items()}
    y_tr = ds["train"].lbls.numpy()
    w = np.where(y_tr == 1, (y_tr == 0).sum() / max((y_tr == 1).sum(), 1), 1.0)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), replacement=True)
    dl = {"train": DataLoader(ds["train"], BATCH_SIZE, sampler=sampler, collate_fn=collate,
                              drop_last=True),
          "val": DataLoader(ds["val"], BATCH_SIZE, shuffle=False, collate_fn=collate),
          "test": DataLoader(ds["test"], BATCH_SIZE, shuffle=False, collate_fn=collate)}

    model = build_model(a.model, stat_dim, a.anchor).to(DEVICE)
    n_par = n_params(model)
    print(f"parameters: {n_par:,}")

    def fwd(seq, reg, st, pr):
        args = [seq.to(DEVICE), reg.to(DEVICE), st.to(DEVICE)]
        return model(*args, pr.to(DEVICE)) if a.anchor else model(*args)

    crit = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        P, Y, V = [], [], []
        for seq, reg, st, pr, lb, vid in dl[split]:
            P.append(torch.sigmoid(fwd(seq, reg, st, pr)).cpu().numpy())
            Y.append(lb.numpy())
            V += vid
        P, Y = np.concatenate(P), np.concatenate(Y)
        s, y, _ = video_arrays(P, Y, V)
        return roc_auc_score(Y, P), roc_auc_score(y, s), average_precision_score(y, s), len(y)

    best, best_state, bad = -1.0, None, 0
    print("  ep    loss   val(win)  val(vid)")
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for seq, reg, st, pr, lb, _ in dl["train"]:
            opt.zero_grad()
            loss = crit(fwd(seq, reg, st, pr), lb.to(DEVICE))
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        vw, vv, _, _ = evaluate("val")
        mark = ""
        if vv > best:
            best, bad, mark = vv, 0, " *"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or mark or ep == 1:
            print(f"  {ep:3d}  {tot / max(len(dl['train']), 1):.4f}   {vw:.4f}    {vv:.4f}{mark}")
        if bad >= PATIENCE:
            print(f"early stopping at epoch {ep}")
            break
    if best_state is None:
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    tw, tv, tap, n_te = evaluate("test")
    print(f"test ({n_te} videos): window AUC {tw:.4f}  video AUC {tv:.4f}  video AP {tap:.4f}")

    meta = {"arch": a.model, "feature": a.feature, "stat_dim": stat_dim, "anchor": a.anchor,
            "aug_scale": list(a.aug_scale), "seed": a.seed, "split": split_name,
            "split_csv": None if a.split == "random" else a.split_csv,
            "cache": os.path.basename(a.cache), "n_params": n_par,
            "norm": {k: np.asarray(v).tolist() for k, v in norm.items()},
            "metrics": {"best_val_video_auc": best, "test_window_auc": tw,
                        "test_video_auc": tv, "test_video_ap": tap,
                        "n_videos": {k: len(v) for k, v in sets.items()}}}
    if a.anchor:
        meta["anchor_prior"] = anchor_prior.state()
        meta["alpha"] = float(torch.nn.functional.softplus(model.alpha).item())
    det = Detector(model, meta, DEVICE)
    print("calibrating z(l), z(p) and validation thresholds on AVLips train / val ...")
    calibrate(det, [samples[i] for i in tr], [samples[i] for i in idx["val"]])
    det.save(out)
    print(f"-> {out}.pt, {out}.json")


if __name__ == "__main__":
    main()
