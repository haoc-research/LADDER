"""Lip landmark trajectories (paper Sec. 4.1).

MediaPipe FaceLandmarker runs on every frame (IMAGE mode, one face). We keep 64 points around the
mouth, center each frame on the midpoint of landmarks 61 and 291 and divide by their distance.
The coordinates are MediaPipe's normalized (x, y, z); the distance is the 3-D distance. Only the
vertical coordinate y is used afterwards. Frames without a face are not interpolated: the video
is split into runs of consecutive detected frames (ladder.resample.split_runs).
"""

from __future__ import annotations

import os

import numpy as np

# The 64 MediaPipe FaceMesh indices. Column order of every trajectory = sorted index order.
LIP_INDICES = sorted(set([
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,          # upper outer lip
    146, 91, 181, 84, 17, 314, 405, 321, 375,                 # lower outer lip
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308,         # upper inner lip
    95, 88, 178, 87, 14, 317, 402, 318, 324,                  # lower inner lip
    164, 393, 168, 2, 326, 97, 212, 432, 216, 436,            # perioral region
    18, 200, 199, 175, 396, 211, 431, 210, 430,
    152, 377, 148, 176, 400,
]))
assert len(LIP_INDICES) == 64
IDX_61 = LIP_INDICES.index(61)
IDX_291 = LIP_INDICES.index(291)

# Four disjoint regions (paper: lower outer lip 9, lower inner lip 9, upper lip 22, perioral 24).
REGIONS = {
    "lower_outer": [84, 17, 314, 405, 321, 375, 146, 91, 181],
    "lower_inner": [95, 88, 178, 87, 14, 317, 402, 318, 324],
    "upper": [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
              78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
    "perioral": [164, 393, 168, 2, 326, 97, 212, 432, 216, 436,
                 18, 200, 199, 175, 396, 211, 431, 210, 430,
                 152, 377, 148, 176, 400],
}
# Column positions of each region in the 64-column trajectory.
REGION_POS = {k: [LIP_INDICES.index(i) for i in v] for k, v in REGIONS.items()}

DEFAULT_TASK = "face_landmarker.task"


class FaceLandmarker:
    """MediaPipe Tasks FaceLandmarker, IMAGE mode, one face, all confidences 0.5."""

    def __init__(self, task_path: str = DEFAULT_TASK):
        if not os.path.exists(task_path):
            raise FileNotFoundError(
                f"{task_path} not found. Download face_landmarker.task (see README) and pass "
                "--task.")
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=task_path), num_faces=1,
            min_face_detection_confidence=0.5, min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5))

    def lips(self, rgb: np.ndarray):
        """(H, W, 3) uint8 RGB -> normalized lip coordinates (64, 3) float32, or None."""
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks:
            return None
        lm = r.face_landmarks[0]
        c = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in LIP_INDICES], dtype=np.float32)
        c = c - (c[IDX_61] + c[IDX_291]) / 2
        c /= np.linalg.norm(c[IDX_291] - c[IDX_61]) + 1e-6
        return c


def extract_video(path: str, landmarker: FaceLandmarker):
    """Returns (frame_idx (n,) int32, y (n, 64) float32, total_frames, container_fps).
    A frame where detection raises is treated as a frame without a face."""
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cfps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames, ys, fi = [], [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        try:
            c = landmarker.lips(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if c is not None:
                frames.append(fi)
                ys.append(c[:, 1])
        except Exception:
            pass
        fi += 1
    cap.release()
    y = np.stack(ys).astype(np.float32) if ys else np.zeros((0, 64), np.float32)
    return np.array(frames, dtype=np.int32), y, total, cfps
