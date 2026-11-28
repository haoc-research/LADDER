"""Paper tables from the long-format AUC csv of the evaluation scripts.

    python scripts/summarize_results.py --csv results/lst_auc.csv
    python scripts/summarize_results.py --csv results/lst_auc.csv results/lst_robust_auc.csv \
        results/pgf_auc.csv --out results/summary.md

Means are over seeds: per generator (or language) first, then over generators. "+-" is the s.d.
over seeds of the per-seed mean. Sections appear when their rows are in the csv:
    in-domain AVLips test AUC
    Table 1      l, p, S per generator, Mean, Unseen (CRF23 / CRF40)
    AP / EER     supplementary material
    Table 3a     fusion weight w            (eval with --ablations)
    Table 3b     direction of the prior     (eval with --ablations)
    Table 3c     fixed vs learned slope     (anchor, mlp256, sigma256 checkpoints)
    PolyGlotFake mean over languages
    Table 4      degraded LipSyncTIMIT      (other conditions)
    Sec. 3.3     IP-LAP AUC of all 15 architecture x feature models at CRF40, seed 42
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from ladder.datasets import LST_GENERATORS as GENS, LST_UNSEEN as UNSEEN

MAIN = ("gated_aug", "shape192", "none")
DIRS = ["mag", "vel_disp", "all192", "acc_disp", "jerk_disp"]
NICE = {"Wav2lip": "W2L", "Wav2lip_GAN": "W2L-G", "Video_Retalking": "VRT", "Diff2Lip": "D2L",
        "IP_LAP": "IP-LAP"}
OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--main_conds", nargs=2, default=["CRF23", "CRF40"])
    ap.add_argument("--split", default="grouped", help="grouped or random")
    ap.add_argument("--out", default="results/summary.md")
    a = ap.parse_args()

    D, IND = {}, {}                      # (cfg, seed, cond, scorer, group) -> value
    for path in a.csv:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] != a.split:
                    continue
                cfg = (r["arch"], r["feature"], r["prior"])
                D[(cfg, r["seed"], r["cond"], r["scorer"], r["group"])] = float(r["value"])
                IND[(cfg, r["seed"])] = float(r["indomain_auc"])
    if not D:
        raise SystemExit(f"no rows with split = {a.split}")
    c23, c40 = a.main_conds
    conds = sorted({k[2] for k in D})

    def seeds(cfg):
        return sorted({k[1] for k in D if k[0] == cfg}, key=lambda s: (len(s), s))

    def per_seed(cfg, cond, sc, groups):
        out = []
        for sd in seeds(cfg):
            v = [D.get((cfg, sd, cond, sc, g)) for g in groups]
            if v and all(x is not None for x in v):
                out.append(np.mean(v))
        return np.array(out)

    def cell(cfg, cond, sc, groups):
        v = per_seed(cfg, cond, sc, groups)
        return (float(v.mean()), float(v.std()), len(v)) if len(v) else (np.nan, np.nan, 0)

    say(f"# Summary ({a.split} split; files: {', '.join(os.path.basename(p) for p in a.csv)})")
    v = [IND[(MAIN, s)] for s in seeds(MAIN) if (MAIN, s) in IND]
    if v:
        say(f"\nIn-domain AVLips test AUC (main model): {np.mean(v):.4f} +- {np.std(v):.4f} "
            f"({len(v)} seeds)")

    # -- Table 1 --
    for cond in (c23, c40):
        if cond not in conds:
            continue
        say(f"\n## Table 1 -- LipSyncTIMIT {cond} (seeds: {', '.join(seeds(MAIN))})")
        say("| | " + " | ".join(NICE[g] for g in GENS) + " | Mean | Unseen |")
        say("|---" * (len(GENS) + 3) + "|")
        for sc in ("l", "p", "S"):
            m, sd, _ = cell(MAIN, cond, sc, GENS)
            say(f"| {sc} | " + " | ".join(f"{cell(MAIN, cond, sc, [g])[0]:.4f}" for g in GENS)
                + f" | {m:.4f} +- {sd:.4f} | {cell(MAIN, cond, sc, UNSEEN)[0]:.4f} |")

    # -- AP / EER --
    if any(k[3] == "S|AP" for k in D):
        say("\n## Video-level AUC / AP / EER (mean over generators)")
        say("| cond | " + " | ".join(f"{sc} {m}" for sc in ("l", "p", "S")
                                    for m in ("AUC", "AP", "EER")) + " |")
        say("|---" * 10 + "|")
        for cond in (c23, c40):
            if cond in conds:
                say(f"| {cond} | " + " | ".join(
                    f"{cell(MAIN, cond, sc + m, GENS)[0]:.4f}"
                    for sc in ("l", "p", "S") for m in ("", "|AP", "|EER")) + " |")

    # -- Table 3a --
    if any(k[3] == "S_w0.25" for k in D):
        say("\n## Table 3a -- fusion weight w (mean over generators)")
        grid = [("0 (l)", "l"), ("0.25", "S_w0.25"), ("0.5", "S_w0.5"), ("0.75", "S_w0.75"),
                ("1 (ours)", "S"), ("1.5", "S_w1.5"), ("2", "S_w2"), ("3", "S_w3"),
                ("inf (p)", "p")]
        say("| w | " + " | ".join(grid[i][0] for i in range(len(grid))) + " |")
        say("|---" * (len(grid) + 1) + "|")
        for cond in (c23, c40):
            if cond in conds:
                say(f"| {cond} | " + " | ".join(f"{cell(MAIN, cond, sc, GENS)[0]:.4f}"
                                               for _, sc in grid) + " |")

    # -- Table 3b --
    if any(k[3].startswith("S_dir:") for k in D):
        say("\n## Table 3b -- direction of the prior score")
        say(f"| direction | in-domain AUC | gain @{c23} | gain @{c40} |")
        say("|---|---|---|---|")
        for d in DIRS:
            ind = cell(MAIN, "AVLips-train", f"indomain_dir:{d}", ["all"])[0]
            g = []
            for c in (c23, c40):
                fu, lo = per_seed(MAIN, c, f"S_dir:{d}", GENS), per_seed(MAIN, c, "l", GENS)
                g.append(float(np.mean(fu - lo)) if len(fu) and len(fu) == len(lo) else np.nan)
            say(f"| {d} | {ind:.4f} | {g[0]:+.4f} | {g[1]:+.4f} |")

    # -- Table 3c --
    variants = [("trained detector l", MAIN, "l"),
                ("+ learned weight on p (anchor)", ("gated_aug", "shape192", "anchor"), "l"),
                ("network on s only (mlp256)", ("mlp256", "shape192", "none"), "l"),
                ("prior score p", MAIN, "p"), ("fused S", MAIN, "S")]
    if any(seeds(cfg) for _, cfg, _ in variants[1:3]):
        say("\n## Table 3c -- fixed vs learned use of the slope")
        say(f"| variant | Mean @{c23} | IP-LAP @{c23} | IP-LAP @{c40} | seeds |")
        say("|---|---|---|---|---|")
        for name, cfg, sc in variants:
            m = cell(cfg, c23, sc, GENS)
            say(f"| {name} | {m[0]:.4f} | {cell(cfg, c23, sc, ['IP_LAP'])[0]:.4f} | "
                f"{cell(cfg, c40, sc, ['IP_LAP'])[0]:.4f} | {m[2]} |")
    sig = ("gated_aug", "sigma256", "none")
    for c in (c23, c40):
        x, y = per_seed(MAIN, c, "l", GENS), per_seed(sig, c, "l", GENS)
        if len(x) and len(x) == len(y):
            say(f"- slope features s vs raw sigma inside the detector @{c}: "
                f"{np.mean(x - y):+.4f} +- {np.std(x - y):.4f} (paired over seeds)")

    # -- PolyGlotFake --
    for cond in [c for c in conds if c.upper().startswith("PGF")]:
        langs = sorted({k[4] for k in D if k[2] == cond and k[0] == MAIN})
        say(f"\n## {cond} (mean over {len(langs)} languages)")
        for sc in ("l", "p", "S"):
            m, sd, n = cell(MAIN, cond, sc, langs)
            say(f"- {sc}: {m:.4f} +- {sd:.4f} ({n} seeds); per language: " + ", ".join(
                f"{g} {cell(MAIN, cond, sc, [g])[0]:.3f}" for g in langs))

    # -- Table 4 --
    rob = [c for c in conds if c not in (c23, c40, "AVLips-train") and not c.upper().startswith("PGF")]
    if rob:
        say("\n## Table 4 -- degraded LipSyncTIMIT (mean over generators)")
        say("| condition | l | p | S | S on IP-LAP |")
        say("|---|---|---|---|---|")
        for c in rob:
            say(f"| {c} | " + " | ".join(f"{cell(MAIN, c, sc, GENS)[0]:.4f}" for sc in ("l", "p", "S"))
                + f" | {cell(MAIN, c, 'S', ['IP_LAP'])[0]:.4f} |")

    # -- Sec. 3.3 --
    cfgs = sorted({k[0] for k in D if k[0][2] == "none" and k[1] == "42"})
    if len(cfgs) > 1 and c40 in conds:
        vals = [(cfg, D.get((cfg, "42", c40, "l", "IP_LAP"))) for cfg in cfgs]
        vals = [(c, v) for c, v in vals if v is not None]
        say(f"\n## Sec. 3.3 -- IP-LAP AUC of the trained detector at {c40}, seed 42: "
            f"{sum(v < 0.5 for _, v in vals)}/{len(vals)} below 0.5")
        say("; ".join(f"{c[0]}+{c[1]} {v:.3f}" for c, v in vals))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
