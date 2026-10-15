"""Measure how long each robot goes unseen by every camera (blind spots).

Uses synced detections, so frame N is the same instant in every camera. A robot
counts as seen in a frame if any camera reads one of its tags (robots.json),
ignoring tag IDs read in fewer than --min-tag-frames frames of a camera
(one-off false positives). Blind-spot durations are in seconds, so they need no
camera calibration; they become the simulator's sensor model.

Usage:
    python motion/blind_spots.py output/2026-09-29_* --out motion/blind_spots_2026-09-29.json
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def runs(mask):
    """Lengths of consecutive True runs in a boolean array."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="synced detection folders, one per camera")
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--min-tag-frames", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    robots = json.loads(Path(args.robots).read_text())
    t2r = {t: r for r, tags in robots.items() for t in tags}
    seen = defaultdict(lambda: defaultdict(set))  # robot -> camera -> frames
    n_frames, fps = 0, None
    for folder in map(Path, args.folders):
        s = json.loads((folder / "summary.json").read_text())
        n_frames = max(n_frames, s["frames_processed"])
        fps = s["fps"]
        rows = list(csv.DictReader(open(folder / "detections.csv")))
        counts = Counter(f"{r['family']}:{r['tag_id']}" for r in rows)
        for r in rows:
            k = f"{r['family']}:{r['tag_id']}"
            if k in t2r and counts[k] >= args.min_tag_frames:
                seen[t2r[k]][folder.name].add(int(r["frame"]))

    out = {"fps": fps, "frames": n_frames, "robots": {}}
    print(f"{'robot':20s} {'seen':>6s} {'blind spots':>11s} {'median':>8s} {'p90':>7s} {'p99':>7s} {'max':>7s}  (seconds)")
    for robot in robots:
        vis = np.zeros(n_frames, bool)
        n_cams = np.zeros(n_frames, int)
        for frames in seen[robot].values():
            idx = np.fromiter(frames, int)
            idx = idx[idx < n_frames]
            vis[idx] = True
            n_cams[idx] += 1
        gaps = runs(~vis) / fps
        visible = runs(vis) / fps
        g = np.sort(gaps)
        print(f"{robot:20s} {vis.mean():6.1%} {len(g):11d} {np.median(g):8.3f} {np.percentile(g, 90):7.3f} "
              f"{np.percentile(g, 99):7.3f} {g.max():7.3f}")
        out["robots"][robot] = {
            "seen_fraction": float(vis.mean()),
            "seen_by_2plus_fraction": float((n_cams >= 2).mean()),
            "blind_spot_s": {"count": int(len(g)), "median": float(np.median(g)),
                             "p90": float(np.percentile(g, 90)), "p99": float(np.percentile(g, 99)),
                             "max": float(g.max()), "samples": [round(float(x), 4) for x in g]},
            "visible_run_s": {"median": float(np.median(visible)),
                              "samples": [round(float(x), 4) for x in np.sort(visible)]},
        }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
