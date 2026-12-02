"""Measure each robot's on-video color from its tag-anchored masks.

The 3D replay (sim/flight3d.py) draws each tumblenaut as a cylinder; the user
wants it in the robot's real color as seen in the footage. For every robot,
sample the video pixels inside tag-fix masks (source == tag, eroded to drop
edge mix-in, sane area) across the rod-camera windows. A plain median washes
out to gray (white enclosure + black cap + net shadow), so each sample keeps
the median of the CHROMATIC pixels (saturation > 60, value > 50) when at
least 4% of the mask is chromatic — the robot's colored wrap — and falls
back to the plain median otherwise.

Writes rigs/vej02_robot_colors.json: robot -> {hex, rgb_video, n_samples}.
hex is the measured color; consumers may lift value for display on white.

Usage:
    python experiments/vej02_robot_colors.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
FOOTAGE = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink"}
PER_WINDOW = 3          # frames sampled per robot per window
AREA = (1_500, 60_000)  # px^2, skip slivers and close-ups dominated by shadow


def window_samples(win_dir, camera):
    """[(robot, frame, mask_path)] spread over the window's tag fixes."""
    sub = next((d for d in win_dir.iterdir() if d.is_dir()), None)
    if sub is None or not (sub / "robots.csv").exists():
        return None, []
    legend = {v: int(k) for k, v in json.loads((sub / "legend.json").read_text()).items()}
    rows = defaultdict(list)
    for r in csv.DictReader(open(sub / "robots.csv")):
        if r["source"] == "tag" and AREA[0] < float(r["area_px"]) < AREA[1]:
            rows[r["robot"]].append(int(r["frame"]))
    picks = []
    for rob, frames in rows.items():
        frames = sorted(set(frames))
        for i in np.linspace(0, len(frames) - 1, min(PER_WINDOW, len(frames))).astype(int):
            f = frames[i]
            mp = sub / "masks" / f"{f:06d}.png"
            if mp.exists():
                picks.append((rob, legend[rob], f, mp))
    video = FOOTAGE / FOLDERS[camera] / f"{sub.name}.MP4"
    return video, picks


def main():
    acc = defaultdict(list)
    for win_dir in sorted((REPO / "output/vej02_dense").iterdir()):
        parts = win_dir.name.split("_", 1)
        if len(parts) != 2 or parts[1] not in FOLDERS:
            continue
        video, picks = window_samples(win_dir, parts[1])
        if not picks or not video.exists():
            continue
        cap = cv2.VideoCapture(str(video))
        for rob, idx, f, mp in picks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            m = (cv2.imread(str(mp), cv2.IMREAD_UNCHANGED) == idx).astype(np.uint8)
            m = cv2.erode(m, np.ones((7, 7), np.uint8))
            if m.sum() < 400:
                continue
            px = img[m > 0]  # BGR
            hsv = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
            chroma = (hsv[:, 1] > 60) & (hsv[:, 2] > 50)
            if chroma.mean() >= 0.04:
                acc[rob].append(np.median(px[chroma], axis=0))
            else:
                acc[rob].append(np.median(px, axis=0))
        cap.release()
        print(f"{win_dir.name}: {len(picks)} samples", flush=True)

    out = {}
    for rob, cols in sorted(acc.items()):
        b, g, r = np.median(np.array(cols), axis=0)
        out[rob] = {"hex": f"#{int(r):02x}{int(g):02x}{int(b):02x}",
                    "rgb_video": [int(r), int(g), int(b)], "n_samples": len(cols)}
        print(f"{rob:16s} {out[rob]['hex']}  ({len(cols)} samples)")
    path = REPO / "rigs/vej02_robot_colors.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
