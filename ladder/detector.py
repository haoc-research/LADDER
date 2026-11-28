"""A trained LADDER checkpoint with its normalization and calibration.

Files of one checkpoint (stem = e.g. runs/ladder_gated_aug_shape192_s42):
    <stem>.pt     model weights (+ arch, feature, stat_dim, anchor)
    <stem>.json   input normalization, calibration of z(l) and z(p), validation thresholds,
                  training metrics. All calibration uses AVLips training (or validation) videos
                  only; no target-domain video is used.

    det = Detector.load("runs/ladder_gated_aug_shape192_s42")
    sc = det.scores(samples)          # window scores: l, p, S, and ablation scorers
"""

from __future__ import annotations

import json
import pickle

import numpy as np
import torch

from .data import pack, video_arrays, video_auc
from .features import transform_stat
from .fusion import FUSION_WEIGHT, ZScore, fuse, thresholds_from_real
from .model import build_model
from .prior import DIRECTIONS, PriorScorer

W_GRID = (0.25, 0.5, 0.75, 1.5, 2.0, 3.0)        # Table 3a
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _arr(x):
    return np.asarray(x, dtype=np.float32)


class Detector:
    def __init__(self, net, meta: dict, device: str = DEVICE):
        self.net = net.to(device).eval()
        self.meta = meta
        self.device = device
        self.feature = meta["feature"]
        self.anchor = bool(meta.get("anchor", False))
        n = meta["norm"]
        self.norm = {k: _arr(v) for k, v in n.items()}
        c = meta.get("calibration")
        self.calib = c
        if c:
            self.z_l = ZScore(**c["logit"])
            self.priors = {d: (PriorScorer.from_state(v["scorer"]), ZScore(**v["z"]))
                           for d, v in c["prior"].items()}
        self.anchor_prior = (PriorScorer.from_state(meta["anchor_prior"])
                             if self.anchor else None)

    # -- io ----------------------------------------------------------
    @classmethod
    def load(cls, stem: str, device: str = DEVICE) -> "Detector":
        ck = torch.load(f"{stem}.pt", map_location=device, weights_only=True)
        with open(f"{stem}.json", encoding="utf-8") as f:
            meta = json.load(f)
        net = build_model(meta["arch"], meta["stat_dim"], meta.get("anchor", False))
        net.load_state_dict(ck["state_dict"])
        return cls(net, meta, device)

    def save(self, stem: str) -> None:
        torch.save({"state_dict": self.net.state_dict(), "arch": self.meta["arch"],
                    "feature": self.feature, "stat_dim": self.meta["stat_dim"],
                    "anchor": self.anchor}, f"{stem}.pt")
        with open(f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=1)

    @classmethod
    def from_legacy(cls, stem: str, device: str = DEVICE) -> "Detector":
        """Checkpoints written by the pre-release training script
        (<stem>.pth, <stem>_scaler.pkl). Calibration must then be recomputed."""
        ck = torch.load(f"{stem}.pth", map_location=device, weights_only=False)
        with open(f"{stem}_scaler.pkl", "rb") as f:
            sc = pickle.load(f)
        anchor = ck.get("prior", "none") == "anchor"
        meta = {"arch": ck["arch"], "feature": ck["feature"], "stat_dim": ck["stat_dim"],
                "anchor": anchor, "seed": ck.get("seed"),
                "norm": {k: np.asarray(sc[k]).tolist() for k in
                         ("seq_mean", "seq_std", "reg_mean", "reg_std", "stat_mean", "stat_std")}}
        if anchor:
            mode = "jerk_disp" if len(sc["prior_mean"]) == 64 else "all192"
            meta["anchor_prior"] = {"mode": mode, "mu": np.asarray(sc["prior_mean"]).tolist(),
                                    "tau": np.asarray(sc["prior_std"]).tolist()}
        net = build_model(ck["arch"], ck["stat_dim"], anchor)
        net.load_state_dict(ck["model_state"])
        return cls(net, meta, device)

    # -- scores ------------------------------------------------------
    @torch.no_grad()
    def logits(self, P, batch: int = 2048) -> np.ndarray:
        """P = pack(samples). Returns the detector score l per window."""
        n = self.norm
        stat = (transform_stat(P[2], self.feature) - n["stat_mean"]) / (n["stat_std"] + 1e-6)
        seq = (P[0] - n["seq_mean"]) / (n["seq_std"] + 1e-6)
        reg = (P[1] - n["reg_mean"]) / (n["reg_std"] + 1e-6)
        pr = self.anchor_prior(P[2]).astype(np.float32) if self.anchor else None
        out = []
        for i in range(0, len(seq), batch):
            sl = slice(i, i + batch)
            args = [torch.tensor(x[sl], dtype=torch.float32, device=self.device)
                    for x in (seq, reg, stat)]
            if self.anchor:
                args.append(torch.tensor(pr[sl], device=self.device))
            out.append(self.net(*args).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def scores(self, samples_or_packed, ablations: bool = False) -> dict:
        """Window scores. Always: l (= z(l)), p (= z(p)), S. With ablations: p_dir:<d>, S_dir:<d>
        for every direction of Table 3b and S_w<w> for the weights of Table 3a."""
        P = samples_or_packed if isinstance(samples_or_packed, tuple) else pack(samples_or_packed)
        zl = self.z_l(self.logits(P))
        out = {"l": zl}
        if self.anchor:                      # the anchor model already contains p
            return out
        dirs = DIRECTIONS if ablations else ("all192",)
        for d in dirs:
            scorer, z = self.priors[d]
            zp = z(scorer(P[2]))
            out[f"p_dir:{d}"], out[f"S_dir:{d}"] = zp, fuse(zl, zp)
        out["p"], out["S"] = out["p_dir:all192"], out["S_dir:all192"]
        if ablations:
            for w in W_GRID:
                out[f"S_w{w:g}"] = fuse(zl, out["p"], w)
        else:
            for k in [k for k in out if k.startswith(("p_dir:", "S_dir:"))]:
                del out[k]
        return out


def calibrate(det: Detector, train_samples: list, val_samples: list | None = None) -> dict:
    """Fill det.meta['calibration'] from the AVLips training split (and validation split).

    logit       mean / std of l over windows of real training videos           -> z(l)
    prior[d]    per-feature mean / std over real training windows, then mean /
                std of the score over the same windows                         -> z(p)
    indomain    video-level AUC of each prior direction on all training videos  (Table 3b)
    val         thresholds at nominal FPR 1/5/10% on real validation videos,
                for l, p and S, also as k std above their mean                  (Sec. 6)
    """
    real = [s for s in train_samples if s["label"] == 0]
    Pr = pack(real)
    lg = det.logits(Pr)
    cal = {"logit": ZScore.fit(lg).state(), "prior": {}, "indomain_auc": {}, "fusion_w": FUSION_WEIGHT}
    stat_all = np.stack([s["stat"] for s in train_samples]).astype(np.float32)
    y_all = np.array([s["label"] for s in train_samples])
    v_all = [s["video"] for s in train_samples]
    for d in DIRECTIONS:
        sc = PriorScorer(d).fit(Pr[2])
        cal["prior"][d] = {"scorer": sc.state(), "z": ZScore.fit(sc(Pr[2])).state()}
        cal["indomain_auc"][d] = video_auc(sc(stat_all), y_all, v_all)
    det.meta["calibration"] = cal
    det.__init__(det.net, det.meta, det.device)          # rebuild scorers
    if val_samples:
        Pv = pack(val_samples)
        sv = det.scores(Pv)
        cal["val"] = {}
        for k in [k for k in ("l", "p", "S") if k in sv]:
            s, y, _ = video_arrays(sv[k], Pv[3], Pv[4])
            if not (y == 0).any():
                raise ValueError("the validation split has no real video")
            cal["val"][k] = thresholds_from_real(s[y == 0])
        det.meta["calibration"] = cal
    return cal
