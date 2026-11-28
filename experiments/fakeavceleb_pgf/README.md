# FakeAVCeleb → PolyGlotFake (System B)

Code for the FakeAVCeleb-trained results of the paper (Table 2 and the System B results of
Sec. 6). The original checkpoints and PolyGlotFake cache were not kept, so a rerun gives numbers
close to, but not identical with, the paper.

```bash
# 1. FakeAVCeleb windows
python experiments/fakeavceleb_pgf/extract_fakeavceleb.py --root <FakeAVCeleb_v1.2> --out features/fakeavceleb

# 2. PolyGlotFake: all real videos, fakes subsampled per language to 5x the real count
python scripts/make_manifest.py pgf --root <PolyGlotFake> --fake_ratio 5 --out manifests/pgf_table2.csv
python scripts/extract_landmarks.py --root <PolyGlotFake> --layout manifest --manifest manifests/pgf_table2.csv --out landmarks/pgf
python scripts/build_cache.py --landmarks landmarks/pgf --root <PolyGlotFake> --layout manifest \
    --manifest manifests/pgf_table2.csv --out caches/pgf_table2_resample25.pkl

# 3. train (3 seeds) and evaluate
python experiments/fakeavceleb_pgf/train_fakeavceleb.py --fac_npz features/fakeavceleb/fakeavceleb_features.npz \
    --pgf_cache caches/pgf_table2_resample25.pkl --seeds 42 1 22 --workpoint --save_dir runs/fac
```

Differences from the AVLips system: FakeAVCeleb windows are not resampled (98.8% of FakeAVCeleb
is 25 fps); all videos of `FakeVideo-FakeAudio` and `FakeVideo-RealAudio` are used as fakes; the
model is trained without augmentation, with a random 15% of the windows for validation.