"""Train on FakeAVCeleb, test on PolyGlotFake per language (System B; the code used for the
paper; steps and differences from the AVLips system: see README.md in this folder).

    python experiments/fakeavceleb_pgf/train_fakeavceleb.py \
        --fac_npz features/fakeavceleb/fakeavceleb_features.npz \
        --pgf_cache caches/pgf_table2_resample25.pkl --seeds 42 1 22 --workpoint --save_dir runs/fac
    # FakeAVCeleb -> LipSyncTIMIT: --eval_target lst --ls_cache caches/lst
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ladder.data import by_video, load_cache, region_of
from ladder.detector import Detector
from ladder.evaluation import load_lst
from ladder.features import STAT_DIM, transform_stat
from ladder.fusion import ZScore, thresholds_from_real
from ladder.model import MODELS, build_model
from ladder.prior import PriorScorer, prior_direction

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH, EPOCHS, PATIENCE = 512, 40, 10
W_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, np.inf)
FPR_LEVELS = (0.01, 0.05, 0.10)
RNG = np.random.default_rng(0)                  # recalibration draws, shared by all cells

# real-minus-fake difference in the share of ~30 fps videos per language (percentage points)
FPS_GAP = {"fr": 36.3, "es": 35.7, "zh": 32.6, "ja": 6.3, "en": -23.0, "ar": -51.7, "ru": -76.8}


def pearson(x, y):
    from scipy import stats
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = float(np.corrcoef(x, y)[0, 1])
    if len(x) <= 2 or abs(r) >= 1:
        return r, float("nan")
    t = r * np.sqrt((len(x) - 2) / (1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), len(x) - 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--fac_npz", required=True)
    ap.add_argument("--pgf_cache", default=None)
    ap.add_argument("--ls_cache", default=None)
    ap.add_argument("--eval_target", default="pgf", choices=["pgf", "lst", "both"])
    ap.add_argument("--model", default="gated_aug", choices=sorted(MODELS))
    ap.add_argument("--feature", default="shape192")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 22])
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--fac_fake_ratio", type=float, default=5.0,
                    help="subsample fake windows to this multiple of the real windows; 0 = all")
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--prior_mode", default="all192",
                    choices=["all192", "jerk_disp", "acc_disp", "vel_disp"])
    ap.add_argument("--workpoint", action="store_true",
                    help="thresholds on held-out real FakeAVCeleb windows, transfer, recalibration")
    ap.add_argument("--recalib", nargs="+", type=int, default=[10, 20, 50, 100])
    ap.add_argument("--recalib_repeats", type=int, default=20)
    ap.add_argument("--csv", default=None, help="per-group results")
    ap.add_argument("--save_dir", default=None, help="save each seed's model in the release format")
    a = ap.parse_args()

    # -- FakeAVCeleb windows --
    d = np.load(a.fac_npz)
    y = d["labels"].astype(np.float32)
    rng = np.random.default_rng(42)
    ridx, fidx = np.where(y == 0)[0], np.where(y == 1)[0]
    print(f"{a.fac_npz}: {len(y)} windows (real {len(ridx)} / fake {len(fidx)})")
    if a.fac_fake_ratio > 0:
        k = min(len(fidx), int(round(a.fac_fake_ratio * len(ridx))))
        fidx = np.sort(rng.choice(fidx, k, replace=False))
    keep = np.sort(np.concatenate([ridx, fidx]))
    print(f"  after subsampling: real {len(ridx)} / fake {len(fidx)}")
    seq = d["seq"][keep].astype(np.float32)
    reg = d["region"][keep].astype(np.float32)
    raw = d["stat"][keep].astype(np.float32)
    lab = y[keep]
    stat = transform_stat(raw, a.feature)
    stat_dim = STAT_DIM[a.feature]

    # normalization and prior score: real FakeAVCeleb windows only
    is_r = lab == 0
    _ridx = np.where(is_r)[0]
    _perm = np.random.default_rng(0).permutation(len(_ridx))
    THR_I = np.sort(_ridx[_perm[len(_ridx) // 2:]])      # half of the reals for thresholds
    norm = {"seq_mean": seq[is_r].mean((0, 1)), "seq_std": seq[is_r].std((0, 1)),
            "reg_mean": reg[is_r].mean(0), "reg_std": reg[is_r].std(0),
            "stat_mean": stat[is_r].mean(0), "stat_std": stat[is_r].std(0)}
    prior = PriorScorer(a.prior_mode).fit(raw[is_r])
    z_p = ZScore.fit(prior(raw[is_r]))

    def nz(s, r, t):
        return ((s - norm["seq_mean"]) / (norm["seq_std"] + 1e-6),
                (r - norm["reg_mean"]) / (norm["reg_std"] + 1e-6),
                (t - norm["stat_mean"]) / (norm["stat_std"] + 1e-6))

    S, R, T = nz(seq, reg, stat)
    n_val = int(len(S) * a.val_frac)
    perm = rng.permutation(len(S))
    va_i, tr_i = perm[:n_val], perm[n_val:]

    # -- targets --
    groups = {}
    if a.eval_target in ("pgf", "both"):
        by = defaultdict(list)
        for s in load_cache(a.pgf_cache):
            by[s.get("lang", "?")].append(s)
        groups.update({("PGF", k): v for k, v in by.items()})
    if a.eval_target in ("lst", "both"):
        groups.update({(f"LST-{c}", g): v for (c, g), v in load_lst(a.ls_cache).items()})
    pack = {}
    for key, ss in groups.items():
        praw = np.stack([x["stat"] for x in ss]).astype(np.float32)
        pS, pR, pT = nz(np.stack([x["seq"] for x in ss]).astype(np.float32),
                        np.stack([region_of(x) for x in ss]).astype(np.float32),
                        transform_stat(praw, a.feature))
        plab = np.array([x["label"] for x in ss], dtype=np.float32)
        pack[key] = (pS, pR, pT, praw, plab, [x["video"] for x in ss])
    keys = sorted(pack)
    shape_v = {k: by_video(prior(v[3]), v[4], v[5]) for k, v in pack.items()}

    per = defaultdict(lambda: defaultdict(list))
    for sd in a.seeds:
        random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sd)
        net = build_model(a.model, stat_dim).to(DEVICE)
        tt = lambda x: torch.tensor(x, dtype=torch.float32)
        ds_tr = TensorDataset(tt(S[tr_i]), tt(R[tr_i]), tt(T[tr_i]), tt(lab[tr_i]))
        ds_va = TensorDataset(tt(S[va_i]), tt(R[va_i]), tt(T[va_i]), tt(lab[va_i]))
        w_ = np.where(lab[tr_i] == 1, (lab[tr_i] == 0).sum() / max((lab[tr_i] == 1).sum(), 1), 1.0)
        dl_tr = DataLoader(ds_tr, BATCH, drop_last=True, sampler=WeightedRandomSampler(
            torch.tensor(w_, dtype=torch.double), len(w_), True))
        dl_va = DataLoader(ds_va, 2048)
        crit = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
        best, best_state, pat = -1.0, None, 0
        print(f"\n[seed {sd}] {len(tr_i)} training / {len(va_i)} validation windows")
        for ep in range(1, EPOCHS + 1):
            net.train()
            for bs, br, bt, bl in dl_tr:
                opt.zero_grad()
                crit(net(bs.to(DEVICE), br.to(DEVICE), bt.to(DEVICE)), bl.to(DEVICE)).backward()
                opt.step()
            sch.step()
            net.eval()
            with torch.no_grad():
                P = np.concatenate([torch.sigmoid(net(bs.to(DEVICE), br.to(DEVICE), bt.to(DEVICE)))
                                    .cpu().numpy() for bs, br, bt, _ in dl_va])
            auc = roc_auc_score(lab[va_i], P)
            if auc > best:
                best, pat = auc, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
            if ep % 5 == 0 or pat == 0:
                print(f"  ep {ep:3d}  val AUC {auc:.4f}  best {best:.4f}")
            if pat >= PATIENCE:
                print(f"  early stop at epoch {ep}")
                break
        net.load_state_dict(best_state)
        net.eval()

        @torch.no_grad()
        def logits(X, Y, Z):
            return np.concatenate([net(*(torch.tensor(v[i:i + 2048], dtype=torch.float32,
                                                      device=DEVICE) for v in (X, Y, Z)))
                                   .cpu().numpy() for i in range(0, len(X), 2048)])

        z_l = ZScore.fit(logits(S[is_r], R[is_r], T[is_r]))
        taus, ksig = {}, {}
        if a.workpoint:
            zm_t = z_l(logits(S[THR_I], R[THR_I], T[THR_I]))
            zs_t = z_p(prior(raw[THR_I]))
            for k, v in {"model": zm_t, "shape": zs_t, "fused": zm_t + a.w * zs_t}.items():
                th = thresholds_from_real(v)
                taus[k] = {f: th["tau"][str(f)] for f in FPR_LEVELS}
                ksig[k] = th["k"]["0.01"]

        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            meta = {"arch": a.model, "feature": a.feature, "stat_dim": stat_dim, "anchor": False,
                    "seed": sd, "split": "fakeavceleb_windows", "trained_on": "FakeAVCeleb",
                    "norm": {k: np.asarray(v).tolist() for k, v in norm.items()},
                    "metrics": {"best_val_window_auc": best},
                    "calibration": {"logit": z_l.state(), "fusion_w": a.w,
                                    "prior": {a.prior_mode: {"scorer": prior.state(),
                                                             "z": z_p.state()}},
                                    "indomain_auc": {}}}
            if a.prior_mode != "all192":
                meta["calibration"]["prior"]["all192"] = meta["calibration"]["prior"][a.prior_mode]
            stem = os.path.join(a.save_dir, f"ladder_fac_{a.model}_{a.feature}_s{sd}")
            Detector(net, meta, DEVICE).save(stem)
            print(f"  saved {stem}.pt / .json")

        for key in keys:
            pS, pR, pT, praw, plab, pvid = pack[key]
            mv = by_video(logits(pS, pR, pT), plab, pvid)
            sv = shape_v[key]
            vs = sorted(mv)
            yy = np.array([mv[v][1] for v in vs])
            if len(set(yy)) < 2:
                continue
            zm = z_l(np.array([mv[v][0] for v in vs]))
            zs = z_p(np.array([sv[v][0] for v in vs]))
            per[key]["model"].append(roc_auc_score(yy, zm))
            per[key]["shape"].append(roc_auc_score(yy, zs))
            for w in W_GRID:
                per[key]["w=inf" if np.isinf(w) else f"w={w:g}"].append(
                    roc_auc_score(yy, zs if np.isinf(w) else zm + w * zs))
            if a.workpoint:
                rm, fm = yy == 0, yy == 1
                for k, v in {"model": zm, "shape": zs, "fused": zm + a.w * zs}.items():
                    per[key][f"wp/{k}/mu_real"].append(float(v[rm].mean()))
                    for f in FPR_LEVELS:
                        per[key][f"wp/{k}/tpr@{int(f * 100)}"].append(float((v[fm] > taus[k][f]).mean()))
                        per[key][f"wp/{k}/fpr@{int(f * 100)}"].append(float((v[rm] > taus[k][f]).mean()))
                    vr, vf = v[rm], v[fm]
                    for N in a.recalib:
                        if len(vr) < N + 10:
                            continue
                        fp, tp = [], []
                        for _ in range(a.recalib_repeats):
                            idx = RNG.permutation(len(vr))
                            cal, ev = vr[idx[:N]], vr[idx[N:]]
                            tau = cal.mean() + ksig[k] * (cal.std() or 1.0)
                            fp.append(float((ev > tau).mean()))
                            tp.append(float((vf > tau).mean()))
                        per[key][f"wp/{k}/N{N}/fpr"].append(float(np.mean(fp)))
                        per[key][f"wp/{k}/N{N}/tpr"].append(float(np.mean(tp)))
        del net

    # -- report --
    mk = f"w={a.w:g}"
    rows = []
    for dom in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == dom and per[k]]
        if dom == "PGF":
            ks.sort(key=lambda k: -FPS_GAP.get(k[1], 0))
        print(f"\n== {dom}: video-level AUC, mean +- s.d. over {len(a.seeds)} seeds ==")
        print(f"{'group':<18}{'l':>16}{'p':>16}{'S (' + mk + ')':>16}")
        col = defaultdict(list)
        for k in ks:
            dk = per[k]
            print(f"{k[1]:<18}" + "".join(f"{np.mean(dk[m]):>10.4f}+-{np.std(dk[m]):.3f}"
                                         for m in ("model", "shape", mk)))
            for m in ("model", "shape", mk):
                col[m].append(np.mean(dk[m]))
            rows.append({"domain": dom, "group": k[1], **{m: float(np.mean(v)) for m, v in dk.items()}})
        print(f"{'mean':<18}" + "".join(f"{np.mean(col[m]):>16.4f}" for m in ("model", "shape", mk)))

    if a.workpoint:
        for dom in sorted({k[0] for k in keys}):
            ks = [k for k in keys if k[0] == dom and per[k]]
            for sc in ("model", "fused"):
                print(f"\n== {dom}, scorer {sc}: threshold from held-out real FakeAVCeleb windows ==")
                print(f"{'group':<18}{'FPR@1%':>8}{'TPR@1%':>8}{'real mean':>11}"
                      + "".join(f"{'N=' + str(n):>16}" for n in a.recalib))
                for k in ks:
                    dk = per[k]
                    line = (f"{k[1]:<18}{np.mean(dk[f'wp/{sc}/fpr@1']):>8.3f}"
                            f"{np.mean(dk[f'wp/{sc}/tpr@1']):>8.3f}{np.mean(dk[f'wp/{sc}/mu_real']):>11.2f}")
                    for n in a.recalib:
                        kk = f"wp/{sc}/N{n}/fpr"
                        line += (f"{np.mean(dk[kk]):>10.3f}/{np.mean(dk[f'wp/{sc}/N{n}/tpr']):.2f}"
                                 if kk in dk else f"{'--':>16}")
                    print(line)

    pg = [k for k in keys if k[0] == "PGF" and per[k] and k[1] in FPS_GAP]
    if len(pg) > 2:
        print("\n== Pearson r between per-language AUC and the real-fake frame-rate gap ==")
        for m in ("model", "shape", mk):
            r, p = pearson([FPS_GAP[k[1]] for k in pg], [np.mean(per[k][m]) for k in pg])
            print(f"  {m:<8} r = {r:+.3f} (p = {p:.3f})")

    if a.csv and rows:
        fields = sorted({f for r in rows for f in r})
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"-> {a.csv}")


if __name__ == "__main__":
    main()
