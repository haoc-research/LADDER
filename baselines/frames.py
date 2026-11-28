"""Face frames for the Xception / MesoInception4 baselines (see baselines/README.md)."""

from __future__ import annotations

import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

N_FRAMES = 10
# The paper's baselines used (104, 177, 123) as the mean of the detector input. The value usually
# given for this model is (104, 117, 123); 177 is kept so that the baseline numbers reproduce.
DETECTOR_MEAN = (104.0, 177.0, 123.0)

_local = threading.local()


class FaceCropper:
    def __init__(self, proto: str, caffemodel: str, size: int):
        for f in (proto, caffemodel):
            if not os.path.exists(f):
                raise FileNotFoundError(f"{f} not found (download links in baselines/frames.py)")
        self.proto, self.caffemodel, self.size = proto, caffemodel, size

    def _net(self):
        import cv2
        if not hasattr(_local, "net"):
            _local.net = cv2.dnn.readNetFromCaffe(self.proto, self.caffemodel)
        return _local.net

    def crop(self, frame):
        """BGR frame -> RGB uint8 face crop (size, size, 3), or None."""
        import cv2
        net = self._net()
        h, w = frame.shape[:2]
        net.setInput(cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300),
                                           DETECTOR_MEAN))
        dets = net.forward()
        best_conf, best_box = 0.0, None
        for i in range(dets.shape[2]):
            conf = float(dets[0, 0, i, 2])
            if conf > best_conf:
                best_conf = conf
                best_box = (dets[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
        if best_conf < 0.5 or best_box is None:
            return None
        x1, y1, x2, y2 = best_box
        pad = int((x2 - x1) * 0.1)
        x1, y1, x2, y2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            return None
        return cv2.cvtColor(cv2.resize(face, (self.size, self.size)), cv2.COLOR_BGR2RGB)

    def video(self, path, label, video_id):
        """-> [{img, label, video}] for up to N_FRAMES frames with a face."""
        import cv2
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < N_FRAMES:
            cap.release()
            return []
        want = set(np.linspace(0, total - 1, N_FRAMES, dtype=int).tolist())
        out, fi = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi in want:
                face = self.crop(frame)
                if face is not None:
                    out.append({"img": face, "label": label, "video": video_id})
            fi += 1
        cap.release()
        return out


def extract(cropper: FaceCropper, jobs, workers: int = 8):
    """jobs: [(path, label, video_id)] -> list of frame samples."""
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda j: _safe(cropper, j), jobs), 1):
            out += r
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} videos, {len(out)} frames", flush=True)
    if jobs and not out:
        raise SystemExit("no face crops at all: check the detector files and that OpenCV reads the videos")
    return out


def _safe(cropper, job):
    try:
        return cropper.video(*job)
    except Exception:
        return []


def cached(path: str, build):
    """Load a frame cache, or build and save it."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    data = build()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    return data
