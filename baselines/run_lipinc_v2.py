r"""
run_lipinc_v2.py -- run the released LIPINC-V2 model on LipSyncTIMIT (authors' code and weights,
unchanged; this script only loops over the videos).

Setup (separate conda env):
    conda create -n lipinc python=3.10 -y
    conda activate lipinc
    conda install -c conda-forge dlib -y
    pip install tensorflow==2.15.0 keras==2.15.0 opencv-python==4.8.0.76 imutils scikit-learn scikit-image "numpy<2"
    git clone https://github.com/skrantidatta/LIPINC-V2
    put shape_predictor_68_face_landmarks.dat (see the LIPINC-V2 README) and this file in that folder

Usage (run from that folder; add --list_only to check the video counts first):
    python run_lipinc_v2.py run --cond crf23 --root <LipSyncTimit_compression23> --filter_regex "(?i)(RealVideo|OriginalAudio)"
    python run_lipinc_v2.py summary
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
GENS = ["Wav2lip", "Wav2lip_GAN", "Video_Retalking", "Diff2Lip", "IP_LAP"]
UNSEEN = ["Video_Retalking", "Diff2Lip", "IP_LAP"]      # unseen in LADDER's AVLips training
FIELDS = ["cond", "group", "video", "label", "real_prob", "fake_score", "error"]


# -- video list ------------------------------------------------------
def list_jobs(root, gens, real_re, filter_re):
    gl = {g.lower(): g for g in gens}
    jobs, unassigned = [], []
    for r, _, files in os.walk(root):
        for f in files:
            if not f.lower().endswith(VIDEO_EXT):
                continue
            rel = os.path.relpath(os.path.join(r, f), root).replace("\\", "/")
            if filter_re and not filter_re.search(rel):
                continue
            dirs = rel.split("/")[:-1]
            g = next((gl[d.lower()] for d in reversed(dirs) if d.lower() in gl), None)
            if g is None and any(real_re.search(d) for d in dirs):
                g = "real"
            (jobs if g else unassigned).append((rel, g))
    return sorted(jobs), unassigned


# -- worker: authors' preprocessing, no TensorFlow ------------------
def preprocess(path):
    """Returns (combined_frames, residue_frames, error)."""
    import numpy as np
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            import utils                      # loads dlib + shape predictor once per process
            length_error, _, comb, res, _, _ = utils.get_color_structure_frames(5, path)
        if length_error:
            return None, None, "video_short"
        comb, res = np.asarray(comb), np.asarray(res)
        if comb.shape != (8, 64, 144, 3) or res.shape != (7, 64, 144, 3):
            return None, None, f"bad_shape_{comb.shape}"
        return comb, res, ""
    except Exception as e:                    # the demo reports every other failure as "no_face"
        return None, None, f"no_face:{type(e).__name__}"


def run(a):
    real_re = re.compile(a.real_regex)
    filter_re = re.compile(a.filter_regex) if a.filter_regex else None
    jobs, unassigned = list_jobs(a.root, a.gens, real_re, filter_re)
    counts = defaultdict(int)
    for _, g in jobs:
        counts[g] += 1
    print(f"[{a.cond}] {a.root}")
    for g in ["real"] + a.gens:
        print(f"   {g:<18}{counts[g]:>6}")
    if unassigned:
        print(f"   unassigned        {len(unassigned):>6}   e.g. {unassigned[:3]}")
    if a.list_only:
        print("expect 202 real and 202 per generator for one audio condition")
        return

    done = set()
    if os.path.exists(a.csv):
        for r in csv.DictReader(open(a.csv, encoding="utf-8")):
            done.add((r["cond"], r["video"]))
    todo = [(rel, g) for rel, g in jobs if (a.cond, rel) not in done]
    print(f"{len(todo)} videos to run ({len(jobs) - len(todo)} already in {a.csv})")
    if not todo:
        return

    from model import LIPINC_V2              # authors' model
    model = LIPINC_V2()
    model.load_weights(a.checkpoint)

    new = not os.path.exists(a.csv)
    with open(a.csv, "a", newline="", encoding="utf-8") as f, \
            ProcessPoolExecutor(max_workers=a.workers) as ex:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        paths = [os.path.join(a.root, rel) for rel, _ in todo]
        nfail = 0
        for i, ((rel, g), (comb, res, err)) in enumerate(
                zip(todo, ex.map(preprocess, paths, chunksize=2)), 1):
            real_p = ""
            if not err:
                p = model.predict([comb[None], res[None]], verbose=0)
                real_p = float(p[0][1])       # demo.py: index 1 = probability of real
            else:
                nfail += 1
            w.writerow({"cond": a.cond, "group": g, "video": rel,
                        "label": 0 if g == "real" else 1,
                        "real_prob": "" if err else f"{real_p:.6f}",
                        "fake_score": "" if err else f"{1 - real_p:.6f}",
                        "error": err})
            if i % 50 == 0 or i == len(todo):
                f.flush()
                print(f"   {i}/{len(todo)}   failed {nfail}", flush=True)


# -- AUC table -------------------------------------------------------
def summary(a):
    from sklearn.metrics import roc_auc_score
    import numpy as np
    rows = list(csv.DictReader(open(a.csv, encoding="utf-8")))
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["cond"]][r["group"]].append(r)

    def auc(real, fake, fill):
        s, y = [], []
        for r in real + fake:
            if r["error"]:
                if fill is None:
                    continue
                s.append(fill)
            else:
                s.append(float(r["fake_score"]))
            y.append(int(r["label"]))
        return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")

    for fill, name in ((0.5, "failed videos scored 0.5"), (None, "failed videos left out")):
        print(f"\n== LIPINC-V2, video-level AUC ({name}) ==")
        print(f"{'cond':<10}" + "".join(f"{g[:10]:>11}" for g in a.gens)
              + f"{'Mean':>8}{'Unseen':>8}{'Pooled':>8}")
        for cond in sorted(by):
            real = by[cond]["real"]
            vals = {g: auc(real, by[cond][g], fill) for g in a.gens if by[cond][g]}
            allfake = [r for g in a.gens for r in by[cond][g]]
            pooled = auc(real, allfake, fill)
            mean = np.nanmean(list(vals.values())) if vals else float("nan")
            un = np.nanmean([vals[g] for g in UNSEEN if g in vals]) if vals else float("nan")
            print(f"{cond:<10}" + "".join(f"{vals.get(g, float('nan')):>11.4f}" for g in a.gens)
                  + f"{mean:>8.4f}{un:>8.4f}{pooled:>8.4f}")

    print("\n== failed videos (preprocessing found no usable face / mouth frames) ==")
    for cond in sorted(by):
        parts = []
        for g in ["real"] + a.gens:
            rs = by[cond][g]
            if rs:
                parts.append(f"{g} {sum(1 for r in rs if r['error'])}/{len(rs)}")
        print(f"  {cond:<10}" + "   ".join(parts))
    print("\nMean = mean over generators (LADDER protocol). Pooled = all generators against the\n"
          "same real videos.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--cond", required=True, help="condition name, e.g. crf23, crf40, blur3")
    r.add_argument("--root", required=True)
    r.add_argument("--gens", nargs="+", default=GENS)
    r.add_argument("--real_regex", default=r"(?i)^real")
    r.add_argument("--filter_regex", default=None)
    r.add_argument("--checkpoint", default="checkpoints/Best_Weights.hdf5")
    r.add_argument("--csv", default="lipinc_v2_scores.csv")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--list_only", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--csv", default="lipinc_v2_scores.csv")
    s.add_argument("--gens", nargs="+", default=GENS)
    a = ap.parse_args()
    if a.cmd == "run":
        if not os.path.exists("shape_predictor_68_face_landmarks.dat"):
            sys.exit("shape_predictor_68_face_landmarks.dat not found in the current folder "
                     "(see the LIPINC-V2 README)")
        run(a)
    else:
        summary(a)


if __name__ == "__main__":
    main()
