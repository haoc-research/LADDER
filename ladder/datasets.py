"""Video lists for the datasets used in the paper. No data is distributed with this repository.

Layouts (pass --layout to the scripts):
    avlips        <root>/0_real/*.mp4, <root>/1_fake/*.mp4
    lipsynctimit  <root>/RealVideo/*.mp4, <root>/FakeVideo-OriginalAudio/<generator>/*.mp4
                  (only the FakeVideo-OriginalAudio condition is used, as in the paper)
    manifest      a csv with columns path,label[,group][,lang]; path relative to <root>.
                  Use it for FakeAVCeleb and PolyGlotFake (see README, "Data").
"""

from __future__ import annotations

import csv
import os

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
LST_GENERATORS = ["Wav2lip", "Wav2lip_GAN", "Video_Retalking", "Diff2Lip", "IP_LAP"]
LST_UNSEEN = ["Video_Retalking", "Diff2Lip", "IP_LAP"]


def _files(d):
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith(VIDEO_EXT))


def list_videos(root: str, layout: str, manifest: str | None = None) -> list[dict]:
    """-> [{rel, label, group, lang}], rel uses forward slashes."""
    out = []
    if layout == "avlips":
        for sub, label in (("0_real", 0), ("1_fake", 1)):
            out += [{"rel": f"{sub}/{f}", "label": label, "group": sub, "lang": ""}
                    for f in _files(os.path.join(root, sub))]
    elif layout == "lipsynctimit":
        out += [{"rel": f"RealVideo/{f}", "label": 0, "group": "real", "lang": ""}
                for f in _files(os.path.join(root, "RealVideo"))]
        for g in LST_GENERATORS:
            d = f"FakeVideo-OriginalAudio/{g}"
            out += [{"rel": f"{d}/{f}", "label": 1, "group": g, "lang": ""}
                    for f in _files(os.path.join(root, d))]
    elif layout == "manifest":
        if not manifest:
            raise SystemExit("--layout manifest needs --manifest <csv>")
        with open(manifest, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                out.append({"rel": r["path"].replace("\\", "/"), "label": int(r["label"]),
                            "group": r.get("group", ""), "lang": r.get("lang", "")})
    else:
        raise SystemExit(f"unknown layout {layout!r}")
    if not out:
        raise SystemExit(f"no videos found under {root} with layout {layout}")
    return out
