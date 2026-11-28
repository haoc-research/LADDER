# Baselines

## Xception, MesoInception4 (retrained under the same protocol)

Download the face detector files
[`deploy.prototxt`](https://github.com/opencv/opencv/raw/3.4.0/samples/dnn/face_detector/deploy.prototxt)
and
[`res10_300x300_ssd_iter_140000.caffemodel`](https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel).

```bash
pip install timm
for s in 42 1 22; do
  python baselines/train_xception_meso.py train --arch xception --root <AVLips> --seed $s
  python baselines/train_xception_meso.py eval --arch xception --ckpt runs/baselines/xception_s$s.pt \
      --cond CRF23=<LipSyncTimit_compression23> CRF40=<LipSyncTimit_compression40> --robust_root data/lst_robust
done
python baselines/train_xception_meso.py summary --csv results/baseline_lst.csv
```

Use `--arch meso` for MesoInception4. The detector input mean is (104, 177, 123), as in the code
used for the paper (the usual value is (104, 117, 123)). Frame caches (`runs/baselines/frames_*.pkl`)
contain face crops of AVLips: do not share them.

## Released weights

| Method | Code |
|---|---|
| LIPINC-V2 | https://github.com/skrantidatta/LIPINC-V2 |
| LipFD | https://github.com/AaronComo/LipFD |
| LRNet | https://github.com/frederickszk/LRNet |
| LipForensics | https://github.com/ahaliassos/LipForensics |

We ran the authors' code and released weights (default branch, August 2026) on our test videos.
`run_lipinc_v2.py` is our batch script for LIPINC-V2 (setup in its header).