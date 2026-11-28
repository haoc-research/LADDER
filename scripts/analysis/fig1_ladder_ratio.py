"""Figure 1: fake-to-real ratio of sigma^(k), k = 0..3, per LipSyncTIMIT generator.

Computed from the LipSyncTIMIT caches (trajectories resampled to 25 fps), all windows pooled:
    ratio_k = mean sigma^(k) over all fake windows of a generator / same over all real windows
    slope ratio = ratio_3 / ratio_0
No training and no calibration are involved. Also prints the per-video version (mean per video
first) and the AUC of the untrained, unstandardized slope score mean(log sigma^k - log sigma^0).

    python scripts/analysis/fig1_ladder_ratio.py --cache_dir caches/lst --cond CRF23 --out figures/fig1.pdf
    python scripts/analysis/fig1_ladder_ratio.py --cache_dir caches/lst --cond CRF40 --no_plot

Paper (CRF=23): ratio_0 from 1.385 (Wav2Lip) to 0.686 (IP-LAP); slope ratio 1.034 to 1.381.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

from ladder.data import load_cache
from ladder.datasets import LST_GENERATORS as GENS

NICE = {"Wav2lip": "Wav2Lip", "Wav2lip_GAN": "Wav2Lip-GAN", "Video_Retalking": "VideoReTalking",
        "Diff2Lip": "Diff2Lip", "IP_LAP": "IP-LAP"}
MARK = {"Wav2lip": "o", "Wav2lip_GAN": "s", "Video_Retalking": "^", "Diff2Lip": "D", "IP_LAP": "v"}


def load_sigmas(cache_dir, cond, suffix="_resample25.pkl"):
    """-> [(sigma array (n_win, 4, n_points), group)] per video. Real videos repeat in every
    generator file, so they are read from the first file only."""
    files = sorted(glob.glob(os.path.join(cache_dir, f"{cond}_*{suffix}")))
    if not files:
        raise SystemExit(f"no {cond}_*{suffix} in {cache_dir}")
    per = defaultdict(list)
    for i, p in enumerate(files):
        gen = os.path.basename(p)[len(cond) + 1: -len(suffix)]
        for s in load_cache(p):
            if int(s["label"]) == 0:
                if i > 0:
                    continue
                key = ("real", s["video"])
            else:
                key = (gen, s["video"])
            per[key].append(np.asarray(s["stat"], dtype=np.float64).reshape(4, -1))
    return [(np.stack(v), k[0]) for k, v in per.items()]


def ratios_window(sig, group):
    real = np.concatenate([s.mean(axis=2) for s, g in sig if g == "real"]).mean(0)
    fake = np.concatenate([s.mean(axis=2) for s, g in sig if g == group]).mean(0)
    return fake / real


def ratios_video(sig, group):
    real = np.stack([s.mean(axis=(0, 2)) for s, g in sig if g == "real"]).mean(0)
    fake = np.stack([s.mean(axis=(0, 2)) for s, g in sig if g == group]).mean(0)
    return fake / real


def slope_auc(sig, group, eps=1e-8):
    from sklearn.metrics import roc_auc_score
    sc, y = [], []
    for s, g in sig:
        if g in ("real", group):
            L = np.log(np.maximum(s, eps))
            sc.append(float((L[:, 1:, :] - L[:, :1, :]).mean()))
            y.append(int(g != "real"))
    return roc_auc_score(y, sc)


def table(sig, name, gens=GENS):
    rows = []
    print(f"\n== {name} ({sum(g == 'real' for _, g in sig)} real videos) ==")
    print(f"{'generator':<17}{'k=0':>8}{'k=1':>8}{'k=2':>8}{'k=3':>8}{'slope':>8}"
          f"{'slope (video)':>15}{'AUC slope':>11}")
    for g in gens:
        if not any(gg == g for _, gg in sig):
            continue
        rw, rv = ratios_window(sig, g), ratios_video(sig, g)
        au = slope_auc(sig, g)
        print(f"{g:<17}" + "".join(f"{x:>8.3f}" for x in rw)
              + f"{rw[3] / rw[0]:>8.3f}{rv[3] / rv[0]:>15.3f}{au:>11.4f}")
        rows.append({"extractor": name, "generator": g,
                     **{f"win_ratio_k{k}": f"{rw[k]:.4f}" for k in range(4)},
                     "win_slope_ratio": f"{rw[3] / rw[0]:.4f}",
                     **{f"video_ratio_k{k}": f"{rv[k]:.4f}" for k in range(4)},
                     "auc_slope": f"{au:.4f}"})
    return rows


def plot(rows, out, width=3.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8,
                                "legend.fontsize": 7})
    data = {r["generator"]: [float(r[f"win_ratio_k{k}"]) for k in range(4)] for r in rows}
    fig, ax = plt.subplots(figsize=(width, width * 0.85))
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    ax.text(3.5, 1.012, "real", va="bottom", ha="right", fontsize=7, color="0.4")
    for g in GENS:
        if g in data:
            y = data[g]
            ax.plot(range(4), y, marker=MARK[g], ms=3.5, lw=1.2, label=f"{NICE[g]} ({y[3] / y[0]:.2f})")
    ax.set_xticks(range(4))
    ax.set_xticklabels([r"$\sigma^{(0)}$", r"$\sigma^{(1)}$", r"$\sigma^{(2)}$", r"$\sigma^{(3)}$"])
    ax.set_xlabel("derivative order")
    ax.set_ylabel("fake / real")
    ax.set_xlim(-0.2, 3.55)
    ax.legend(title=r"generator (slope ratio $\sigma^{(3)}/\sigma^{(0)}$)", title_fontsize=7,
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--cond", default="CRF23")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default="figures/fig1_ladder_ratio.pdf")
    ap.add_argument("--no_plot", action="store_true")
    a = ap.parse_args()

    rows = table(load_sigmas(a.cache_dir, a.cond), f"MediaPipe {a.cond}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if not a.no_plot:
        plot(rows, a.out)


if __name__ == "__main__":
    main()
