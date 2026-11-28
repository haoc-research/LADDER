"""Write a video manifest (path,label,group,lang) for datasets without a fixed folder layout.

PolyGlotFake: <root>/real/<lang>/*.mp4 and <root>/fake/to_<lang>/*.mp4, seven languages.
    python scripts/make_manifest.py pgf --root <PolyGlotFake root> --out manifests/pgf.csv
    # the per-language subset used for the AVLips -> PolyGlotFake cell (at most 150 real and 300
    # fake videos per language, random.Random(42), same order as the original sampling code)
    python scripts/make_manifest.py pgf --root <...> --sample 150 300 --out manifests/pgf_r150_f300.csv
    # the set of Table 2 (FakeAVCeleb -> PolyGlotFake): all real videos, fakes subsampled per
    # language to 5x the real count (random.Random(42) over the sorted paths)
    python scripts/make_manifest.py pgf --root <...> --fake_ratio 5 --out manifests/pgf_table2.csv
    # exactly the videos of an existing window cache (ids "real/<name>" / "fake/<name>" + lang)
    python scripts/make_manifest.py pgf --root <...> --from_cache old_pgf_cache.pkl --out manifests/pgf_same.csv

The manifest is the input of extract_landmarks.py / build_cache.py with --layout manifest.
"""

from __future__ import annotations

import argparse
import csv
import os
import random

PGF_LANGS = ["ar", "en", "es", "fr", "ja", "ru", "zh"]


def pgf_rows(root, sample=None, fake_ratio=None, seed=42):
    rng = random.Random(seed)
    rows = []
    for lang in PGF_LANGS:
        real_dir = os.path.join(root, "real", lang)
        fake_dir = os.path.join(root, "fake", f"to_{lang}")
        if not (os.path.isdir(real_dir) and os.path.isdir(fake_dir)):
            print(f"  {lang}: folder missing, skipped")
            continue
        real = [f for f in os.listdir(real_dir) if f.endswith(".mp4")]
        fake = [f for f in os.listdir(fake_dir) if f.endswith(".mp4")]
        if sample:                              # per-language subset, listdir order
            real = rng.sample(real, min(sample[0], len(real)))
            fake = rng.sample(fake, min(sample[1], len(fake)))
        elif fake_ratio:                        # all reals, fakes = ratio x reals, sorted order
            real, fake = sorted(real), sorted(fake)
            n_take = min(len(fake), int(round(fake_ratio * len(real))))
            if n_take < len(fake):
                fake = sorted(rng.sample(fake, n_take))
        rows += [(f"real/{lang}/{f}", 0, "real", lang) for f in real]
        rows += [(f"fake/to_{lang}/{f}", 1, "fake", lang) for f in fake]
        print(f"  {lang}: real {len(real)}, fake {len(fake)}")
    return rows


def pgf_rows_from_cache(root, cache):
    """Videos of a PGF window cache: real -> real/<lang>/<name>, fake -> fake/to_<lang>/<name>."""
    from ladder.data import load_cache
    seen, rows, missing = set(), [], []
    for s in load_cache(cache):
        name, lang, lab = os.path.basename(str(s["video"]).replace("\\", "/")), s["lang"], int(s["label"])
        if (lab, lang, name) in seen:
            continue
        seen.add((lab, lang, name))
        rel = f"real/{lang}/{name}" if lab == 0 else f"fake/to_{lang}/{name}"
        if not os.path.exists(os.path.join(root, rel)):
            missing.append(rel)
        rows.append((rel, lab, "real" if lab == 0 else "fake", lang))
    if missing:
        print(f"  {len(missing)} videos not found under {root}, e.g. {missing[:3]}")
    for lang in PGF_LANGS:
        r = sum(1 for x in rows if x[3] == lang and x[1] == 0)
        f = sum(1 for x in rows if x[3] == lang and x[1] == 1)
        print(f"  {lang}: real {r}, fake {f}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("dataset", choices=["pgf"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", nargs=2, type=int, default=None, metavar=("N_REAL", "N_FAKE"))
    ap.add_argument("--fake_ratio", type=float, default=None,
                    help="keep all real videos and fake_ratio x as many fakes per language")
    ap.add_argument("--from_cache", default=None, help="take the video list of this cache")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if sum(bool(x) for x in (a.sample, a.fake_ratio, a.from_cache)) > 1:
        raise SystemExit("use only one of --sample, --fake_ratio, --from_cache")

    rows = (pgf_rows_from_cache(a.root, a.from_cache) if a.from_cache
            else pgf_rows(a.root, a.sample, a.fake_ratio, a.seed))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "group", "lang"])
        w.writerows(rows)
    print(f"{len(rows)} videos -> {a.out}")


if __name__ == "__main__":
    main()
