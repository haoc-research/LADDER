"""
make_corruptions.py -- degraded copies of LipSyncTIMIT for the robustness study (Table 4).

    python scripts/make_corruptions.py --src <LipSyncTimit_compression23> --out data/lst_robust \
        --filter_regex "RealVideo|OriginalAudio"

For every condition it writes <out>/<condition>/<same relative path as in src>.
Frame rate and frame count are kept exactly (checked with ffprobe after encoding),
because the frame rate is part of what the paper measures.

Conditions (all re-encoded with libx264, yuv420p, preset medium):
  reenc23          no filter, CRF 23   -> control: effect of re-encoding alone
  crf28 .. crf40   no filter, CRF 28/32/36/40
  blur1..blur3     Gaussian blur sigma 1/2/3 px, then CRF 23
  noise10, noise20 temporal noise (ffmpeg noise, strength 10/20), then CRF 23
  down2, down4     downscale by 2/4 and back to the original size, then CRF 23
  dark1, dark2     lower brightness and contrast, then CRF 23

Needs ffmpeg and ffprobe on PATH (conda install -c conda-forge ffmpeg).
Safe to stop and rerun: finished outputs are skipped.
Then run extract_landmarks.py and build_cache.py on every condition folder (--cond <name>).
"""
import argparse
import csv
import json
import os
import subprocess
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")

# name -> (video filter or None, crf)
CONDITIONS = {
    "reenc23": (None, 23),
    "crf28": (None, 28),
    "crf32": (None, 32),
    "crf36": (None, 36),
    "crf40": (None, 40),
    "blur1": ("gblur=sigma=1", 23),
    "blur2": ("gblur=sigma=2", 23),
    "blur3": ("gblur=sigma=3", 23),
    "noise10": ("noise=alls=10:allf=t", 23),
    "noise20": ("noise=alls=20:allf=t", 23),
    "down2": ("DOWN2", 23),
    "down4": ("DOWN4", 23),
    "dark1": ("eq=brightness=-0.15:contrast=0.75", 23),
    "dark2": ("eq=brightness=-0.30:contrast=0.55", 23),
}


def probe(path):
    """Return (width, height, avg_frame_rate string, number of decoded frames)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
           "-show_entries", "stream=width,height,avg_frame_rate,nb_read_frames",
           "-of", "json", path]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    return int(s["width"]), int(s["height"]), s["avg_frame_rate"], int(s["nb_read_frames"])


def build_filter(vf, w, h):
    if vf in ("DOWN2", "DOWN4"):
        k = 2 if vf == "DOWN2" else 4
        dw, dh = max(2, (w // k) // 2 * 2), max(2, (h // k) // 2 * 2)
        return f"scale={dw}:{dh}:flags=area,scale={w}:{h}:flags=bicubic"
    return vf


def encode(src, dst, vf, crf, fps_flag):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src]
    if vf:
        cmd += ["-vf", vf]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-threads", "2"] + fps_flag + ["-c:a", "copy", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and "-c:a" in cmd:
        # some sources have audio that cannot be copied into mp4: drop audio
        cmd = cmd[: cmd.index("-c:a")] + ["-an", dst]
        r = subprocess.run(cmd, capture_output=True, text=True)
    return r


def fps_flag_supported():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, text=True)
    return ["-fps_mode", "passthrough"] if "fps_mode" in r.stdout else ["-vsync", "0"]


def job(src, dst, cond, fps_flag):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return cond, src, "skip", ""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        w, h, fps_in, n_in = probe(src)
    except Exception as e:  # noqa: BLE001
        return cond, src, "probe_fail", str(e)[:200]
    vf_tmpl, crf = CONDITIONS[cond]
    vf = build_filter(vf_tmpl, w, h) if vf_tmpl else None
    tmp = dst + ".part.mp4"
    r = encode(src, tmp, vf, crf, fps_flag)
    if r.returncode != 0:
        if os.path.exists(tmp):
            os.remove(tmp)
        return cond, src, "encode_fail", r.stderr[-300:]
    _, _, fps_out, n_out = probe(tmp)
    if fps_out != fps_in or n_out != n_in:
        os.remove(tmp)
        return cond, src, "mismatch", f"fps {fps_in}->{fps_out}, frames {n_in}->{n_out}"
    os.replace(tmp, dst)
    return cond, src, "ok", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="LipSyncTIMIT root to corrupt (CRF=23 version)")
    ap.add_argument("--out", required=True, help="output root; one subfolder per condition")
    ap.add_argument("--conditions", default=",".join(CONDITIONS),
                    help="comma-separated subset, e.g. crf28,crf32")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N videos (for a quick test)")
    ap.add_argument("--filter_regex", default=None,
                help="keep only videos whose relative path matches")
    a = ap.parse_args()

    conds = [c.strip() for c in a.conditions.split(",") if c.strip()]
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        sys.exit(f"unknown conditions: {bad}")

    videos = []
    for root, _, files in os.walk(a.src):
        for f in sorted(files):
            if f.lower().endswith(VIDEO_EXT):
                videos.append(os.path.join(root, f))
    videos.sort()
    if a.filter_regex:
        rx = re.compile(a.filter_regex)
        videos = [v for v in videos
                    if rx.search(os.path.relpath(v, a.src).replace("\\", "/"))]
    if a.limit:
        videos = videos[: a.limit]
    if not videos:
        sys.exit(f"no videos found under {a.src}")
    print(f"{len(videos)} videos x {len(conds)} conditions")

    fps_flag = fps_flag_supported()
    tasks = []
    for c in conds:
        for v in videos:
            rel = os.path.splitext(os.path.relpath(v, a.src))[0] + ".mp4"
            tasks.append((v, os.path.join(a.out, c, rel), c))

    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "make_corruptions_log.csv")
    counts = {}
    with open(log_path, "a", newline="", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=a.workers) as ex:
        wr = csv.writer(fh)
        futs = [ex.submit(job, s, d, c, fps_flag) for s, d, c in tasks]
        for i, fu in enumerate(as_completed(futs), 1):
            cond, src, status, msg = fu.result()
            counts[(cond, status)] = counts.get((cond, status), 0) + 1
            if status not in ("ok", "skip"):
                wr.writerow([cond, src, status, msg])
                fh.flush()
            if i % 200 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} done")

    print("\ncondition   ok   skip  failed")
    for c in conds:
        ok = counts.get((c, "ok"), 0)
        sk = counts.get((c, "skip"), 0)
        fail = sum(v for (cc, st), v in counts.items() if cc == c and st not in ("ok", "skip"))
        print(f"{c:<10}{ok:>5}{sk:>7}{fail:>8}")
    print(f"\nfailures (if any) are listed in {log_path}")


if __name__ == "__main__":
    main()