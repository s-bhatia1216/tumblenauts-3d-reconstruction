"""In-window anchor-tag detections for a per-parabola rig solve.

The shipped rig (rigs/vej02_rig_solution.json) was solved from the first
10 min of each file. Measured 2026-12-03: during p01 the rod cameras' anchor
tags sit 17-32 px from those medians (the cameras drift ~1 deg over the
half) and the net-mounted tags (4-9) move with the net by up to 90 px
between parabolas. So each parabola needs its own camera poses, solved
from anchors seen INSIDE its window.

Samples every 0.5 s of the p01 window on the five static cameras, keeps
tag36h11 reads with margin >= 25, and writes output/p01_multicam/anchors_rig/
<cam>__<stem>.json in the flight_anchors format that rig_bundle.py reads.
Then: python reconstruction/rig_bundle.py --detections output/p01_multicam/anchors_rig \
          --out rigs/p01_rig_solution.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from pupil_apriltags import Detector

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
sys.path.insert(0, str(REPO / "reconstruction"))
import video_io  # noqa: E402

FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka"}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1      # parabola number
EVERY_S, PAD = 0.5, 5.0

para = next(p for p in json.loads((REPO / "rigs/vej02_parabolas.json").read_text())["parabolas"]
            if p["parabola"] == N)
out_dir = REPO / f"output/p{N:02d}_multicam/anchors_rig"
out_dir.mkdir(parents=True, exist_ok=True)
det = Detector(families="tag36h11", nthreads=6, quad_decimate=1.0)
for cam, folder in FOLDERS.items():
    c = para["cameras"][cam]
    video = ROOT / folder / c["file"]
    out = out_dir / f"{cam}__{video.stem}.json"
    if out.exists():
        print(f"skip {cam}", flush=True)
        continue
    w, h, fps, _ = video_io.probe(video)
    first, last, step = int((c["start_s"] - PAD) * fps), int((c["end_s"] + PAD) * fps), int(EVERY_S * fps)
    frames, ids = {}, {}
    for idx, gray in video_io.frames(video, color=False, start_frame=first):
        if idx > last:
            break
        if (idx - first) % step:
            continue
        good = {t.tag_id: {"corners": t.corners.tolist(), "margin": round(float(t.decision_margin), 1)}
                for t in det.detect(np.ascontiguousarray(gray)) if t.decision_margin >= 25}
        if good:
            frames[idx] = good
            for i in good:
                ids[i] = ids.get(i, 0) + 1
    out.write_text(json.dumps({"camera": cam, "video": str(video), "fps": fps, "every_s": EVERY_S,
                               "window": [c["start_s"] - PAD, c["end_s"] + PAD], "frames": frames}))
    print(f"{cam}: {len(frames)} sampled frames with tags, per id {dict(sorted(ids.items()))}", flush=True)
print("P01 ANCHORS DONE", flush=True)
