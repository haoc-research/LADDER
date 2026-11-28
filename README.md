# LADDER: Landmark-Only Lip-Sync Deepfake Detection Across Generators and Languages

**WACV 2027 Workshops (SynRDinBAS)** · [arXiv:2604.16808](https://arxiv.org/abs/2604.16808)
LADDER detects lip-sync deepfakes from the trajectories of 64 lip landmarks only: no pixels and
no audio. It resamples every trajectory to 25 fps (frame rate is a confounding factor whose
direction changes across languages) and combines a small trained detector (308,548 parameters)
with a training-free prior score: the mean of the slope features
log σ⁽ᵏ⁾ − log σ⁽⁰⁾, standardized on real videos only.

![LADDER pipeline](assets/pipeline.png)

## Installation

```bash
conda create -n ladder python=3.13 -y
conda activate ladder
pip install -r requirements.txt
pip install -e .
# MediaPipe face landmark model
curl -L -o face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## Data

**This repository contains no videos, landmarks or features of any dataset.** Request each dataset
from its authors and follow its license. Caches and landmarks produced by the scripts are derived
data; some licenses (LipSyncTIMIT, FakeAVCeleb) forbid sharing them.

| Dataset | Use | Source | `--layout` |
|---|---|---|---|
| AVLips | training (System A) | via [LipFD](https://github.com/AaronComo/LipFD) | `avlips`: `0_real/`, `1_fake/` |
| LipSyncTIMIT | test, CRF=23 / 40 | via [LIPINC-V2](https://github.com/skrantidatta/LIPINC-V2) | `lipsynctimit`: `RealVideo/`, `FakeVideo-OriginalAudio/<generator>/` |
| PolyGlotFake | test, 7 languages | [tobuta/PolyGlotFake](https://github.com/tobuta/PolyGlotFake) | `manifest` (`scripts/make_manifest.py pgf`) |
| FakeAVCeleb | training (System B) | [DASH-Lab/FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb) (request form) | see `experiments/fakeavceleb_pgf/` |

`splits/avlips_grouped.csv` is the AVLips split grouped by source video and scene (4,975 / 976 /
1,030 videos). It lists file names and labels only. `scripts/match_sources.py` and
`scripts/export_split.py` rebuild it from the videos.

## Reproducing the paper (AVLips → LipSyncTIMIT)

```bash
# 1. landmarks (MediaPipe on every frame)
python scripts/extract_landmarks.py --root <AVLips> --layout avlips --out landmarks/avlips
python scripts/extract_landmarks.py --root <LipSyncTimit_compression23> --layout lipsynctimit --out landmarks/lst_crf23
python scripts/extract_landmarks.py --root <LipSyncTimit_compression40> --layout lipsynctimit --out landmarks/lst_crf40

# 2. resampling to 25 fps, windows (25 frames, stride 5), features
python scripts/build_cache.py --landmarks landmarks/avlips --root <AVLips> --layout avlips --out caches/avlips_resample25.pkl
python scripts/build_cache.py --landmarks landmarks/lst_crf23 --root <LipSyncTimit_compression23> --layout lipsynctimit --cond CRF23 --out caches/lst
python scripts/build_cache.py --landmarks landmarks/lst_crf40 --root <LipSyncTimit_compression40> --layout lipsynctimit --cond CRF40 --out caches/lst

# 3. training (gated_aug, shape192, grouped split), three seeds
for s in 42 1 22; do python scripts/train.py --cache caches/avlips_resample25.pkl --seed $s; done

# 4. evaluation, Tables 1 and 3
python scripts/eval_lipsynctimit.py --lst_cache caches/lst --ablations --scores_csv results/lst_scores.csv \
    --ckpt runs/ladder_gated_aug_shape192_s42 runs/ladder_gated_aug_shape192_s1 runs/ladder_gated_aug_shape192_s22
python scripts/summarize_results.py --csv results/lst_auc.csv

# 5. thresholds across domains and recalibration with N real target videos (Sec. 6)
python scripts/recalibrate.py --scores_csv results/lst_scores.csv --n 10 20 50 \
    --ckpt runs/ladder_gated_aug_shape192_s42 runs/ladder_gated_aug_shape192_s1 runs/ladder_gated_aug_shape192_s22
```

## Repository structure

* `ladder/`: core package (landmarks, resampling, features, model, prior score, fusion)
* `scripts/`: extraction, caches, training, evaluation, recalibration; `scripts/analysis/`: the
  analyses of the paper (Figure 1, FAN check, design motivation, one-class, landmark shift)
* `experiments/fakeavceleb_pgf/`: FakeAVCeleb → PolyGlotFake (Table 2)
* `baselines/`: Xception, MesoInception4, LIPINC-V2
* `splits/`: the grouped AVLips split

## Notes

* Decision thresholds do not transfer across domains. Recalibrate on real videos of the target
  domain before use (`scripts/recalibrate.py`). Limitations are discussed in Sec. 7 of the paper.

## Citation

```bibtex
@article{chen2026ladder,
  title   = {{LADDER}: Landmark-Only Lip-Sync Deepfake Detection Across Generators and Languages},
  author  = {Chen, Hao and Xu, Junnan},
  journal = {arXiv preprint arXiv:2604.16808},
  year    = {2026},
  note    = {Accepted to the WACV 2027 Workshops (SynRDinBAS)}
}
```

## License and intended use

The code is released under the MIT License (`LICENSE`). It is intended for research on the
detection of manipulated media. The datasets are not covered by this license; each has its own
terms, several of which allow non-commercial research use only. Detection scores are not proof
that a video is fake or real; do not use them as the only basis for decisions about people.
