"""Detect tags in every camera at the same instants, using sync.json.

For multi-camera work (bundle adjustment, triangulation) the cameras must be
compared at the same moment. This picks instants on the reference clock every
--every seconds, converts each to the nearest frame of each camera (offset +
clock drift from sync.json), and runs tag detection only on those frames.

Usage:
    python detect_synced.py output/2026-10-15_sync/sync.json --every 0.25 --out output/2026-10-15_synced_tags
    python progress.py output/2026-10-15_synced_tags/*        # live progress

Writes <out>/<camera>/detections.csv with an extra `instant` column (index on
the common time grid) plus progress.json.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import video_io
from detect_tags import make_detectors, detect_frame, side_length, tag_key


def cam_frame(sync, ref_t):
    off = sync["offset_s"] + sync["drift"] * (ref_t - sync["ref_time_anchor"])
    return int(round((ref_t - off) * sync["fps"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sync_json")
    ap.add_argument("--every", type=float, default=0.25, help="seconds between instants")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="*", help="default: all cameras in sync.json")
    ap.add_argument("--min-side", type=float, default=20)
    ap.add_argument("--decimate", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    s = json.loads(Path(args.sync_json).read_text())
    t0, t1 = s["start_ref_s"], s["end_ref_s"]
    instants = np.arange(t0 + 0.5, t1 - 0.5, args.every)
    cams = args.cameras or [c for c in s["cameras"]]
    for name in cams:
        sync = s["cameras"][name]
        targets = {cam_frame(sync, t): k for k, t in enumerate(instants)}
        out = Path(args.out) / name
        out.mkdir(parents=True, exist_ok=True)
        w, h, _, n = video_io.probe(sync["source"])
        detectors = make_detectors("tag16h5 tag25h9", args.decimate, args.threads)
        min_side = args.min_side * w / 3840
        first, last = min(targets), max(targets)
        done = 0
        with open(out / "detections.csv", "w", newline="") as fh:
            cw = csv.writer(fh)
            cw.writerow(["instant", "ref_time_s", "frame", "family", "tag_id", "cx", "cy", "side_px",
                         "corners", "decision_margin"])
            for idx, gray in video_io.frames(sync["source"], start_frame=first):
                if idx > last:
                    break
                k = targets.get(idx)
                if k is None:
                    continue
                for d in detect_frame(detectors, gray, 10.0, 0, min_side):
                    cw.writerow([k, round(float(instants[k]), 4), idx, d.tag_family.decode(), d.tag_id,
                                 round(float(d.center[0]), 2), round(float(d.center[1]), 2),
                                 round(side_length(d.corners), 2),
                                 json.dumps(np.round(d.corners, 2).tolist()), round(float(d.decision_margin), 1)])
                done += 1
                if done % 20 == 0:
                    fh.flush()
                    (out / "progress.json").write_text(json.dumps({"frame": done, "total": len(targets), "done": False}))
        (out / "progress.json").write_text(json.dumps({"frame": len(targets), "total": len(targets), "done": True}))
        (Path(args.out) / "instants.json").write_text(json.dumps(
            {"every_s": args.every, "ref_times_s": [round(float(t), 4) for t in instants]}))
        print(f"{name}: {done} instants processed")


if __name__ == "__main__":
    main()
