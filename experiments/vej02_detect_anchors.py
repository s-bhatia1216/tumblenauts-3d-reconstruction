"""Detect tag36h11 anchor tags in the first 10 min of every rig-camera flight file.

Samples every 2 s, keeps detections with decision margin >= 25, writes raw
corners to output/flight_anchors/<camera>__<stem>.json for the pose solver.
"""
import json
from pathlib import Path

import numpy as np
from pupil_apriltags import Detector

import sys
sys.path.insert(0, "/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction/reconstruction")
import video_io  # noqa: E402

ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
OUT = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction/output/flight_anchors")
OUT.mkdir(parents=True, exist_ok=True)
CAMS = {"Blue": "blue_rod", "Pink": "pink_rod", "BluePolka": "blue_polka",
        "PinkPolka": "pink_polka", "BlackPolka": "black_polka"}
END_S, EVERY_S = 600.0, 2.0

det = Detector(families="tag36h11", nthreads=6, quad_decimate=1.0)
for folder, cam in CAMS.items():
    for f in sorted((ROOT / folder).glob("*.MP4")):
        out = OUT / f"{cam}__{f.stem}.json"
        if out.exists():
            print(f"skip {out.name}", flush=True)
            continue
        w, h, fps, n = video_io.probe(f)
        step, last = int(round(EVERY_S * fps)), int(END_S * fps)
        nxt, frames = 0, {}
        for idx, gray in video_io.frames(f, color=False):
            if idx > last:
                break
            if idx < nxt:
                continue
            nxt = idx + step
            good = {t.tag_id: {"corners": t.corners.tolist(), "margin": round(float(t.decision_margin), 1)}
                    for t in det.detect(np.ascontiguousarray(gray)) if t.decision_margin >= 25}
            if good:
                frames[idx] = good
        ids = {}
        for fr in frames.values():
            for i in fr:
                ids[i] = ids.get(i, 0) + 1
        out.write_text(json.dumps({"camera": cam, "video": str(f), "fps": fps,
                                   "every_s": EVERY_S, "end_s": END_S, "frames": frames}))
        print(f"{cam} {f.stem}: {len(frames)}/{int(END_S/EVERY_S)} sampled frames have tags, "
              f"per id {dict(sorted(ids.items()))}", flush=True)
print("ANCHOR DETECTION DONE", flush=True)
