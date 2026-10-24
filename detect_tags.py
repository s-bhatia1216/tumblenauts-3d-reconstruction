"""Detect AprilTags in robot videos and log every detection per frame.

Usage:
    python detect_tags.py "TN Videos 09:23/4k_60fps/DJI_20260923141040_0003_D.MP4"
    python detect_tags.py "TN Videos 09:23" --annotate      # every .MP4 under a folder

For each video this writes to output/<video_stem>/:
    detections.csv   one row per (frame, tag): id, center, corners, decision margin
    annotated.mp4    (with --annotate) video with tag outlines + IDs drawn
and prints a summary of how many frames each tag was read in.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from pupil_apriltags import Detector

import video_io

# The robots carry tag16h5 tags on their sides and a tag25h9 tag underneath.
# tag16h5 has only 30 codes and a small Hamming distance, so it produces many
# spurious detections on background clutter; those are all tiny (<50 px per
# side in 4K), while real tags on the robots are >120 px. The size filter is
# what removes them -- lower --min-side if robots are filmed from farther away.
DEFAULT_FAMILIES = "tag16h5 tag25h9"
DEFAULT_MIN_MARGIN = 10.0
DEFAULT_MAX_HAMMING = 0
DEFAULT_MIN_SIDE = 80.0


def load_names(path):
    """Optional robots.json, {"Robot 7": ["tag16h5:6", "tag16h5:7"], ...} -> {tag_key: robot}."""
    if path and Path(path).exists():
        return {tag: robot for robot, tags in json.loads(Path(path).read_text()).items() for tag in tags}
    return {}


def tag_key(d):
    return f"{d.tag_family.decode()}:{d.tag_id}"


def side_length(corners):
    return float(np.mean(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)))


def make_detectors(families, decimate, threads):
    # One detector per family: a single multi-family detector lets tag16h5
    # claim quads first and silently drops the tag25h9 reads.
    return [
        Detector(
            families=fam,
            nthreads=threads,
            quad_decimate=decimate,  # 1.0 = full res (slow, best for small/far tags)
            quad_sigma=0.0,
            refine_edges=1,
            decode_sharpening=0.25,
        )
        for fam in families.split()
    ]


def detect_frame(detectors, gray, min_margin, max_hamming, min_side):
    return [
        d for det in detectors for d in det.detect(gray)
        if d.hamming <= max_hamming and d.decision_margin >= min_margin
        and side_length(d.corners) >= min_side
    ]


def write_progress(out_dir, frame, total, done=False):
    """For progress.py: lets a long run be watched without reading logs."""
    (out_dir / "progress.json").write_text(json.dumps({"frame": frame, "total": total, "done": done}))


def draw(frame, dets, names):
    for d in dets:
        pts = d.corners.astype(int)
        cv2.polylines(frame, [pts], True, (0, 255, 0), 6)
        cx, cy = d.center.astype(int)
        label = names.get(tag_key(d), tag_key(d))
        cv2.putText(frame, label, (cx - 60, pts[:, 1].min() - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 5, cv2.LINE_AA)
    return frame


def process_video(path, args, names):
    w, h, fps, n = video_io.probe(path)

    out_dir = Path(args.out) / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    detectors = make_detectors(args.families, args.decimate, args.threads)
    min_side = args.min_side * w / 3840  # --min-side is specified for 4K

    writer = None
    if args.annotate:
        writer = video_io.H264Writer(out_dir / "annotated.mp4", fps / args.stride, (w // 2, h // 2))

    print(f"== {path.name}: {w}x{h} @ {fps:.2f} fps, {n} frames")
    frames_seen = 0
    frames_with_tag = 0
    per_tag = {}
    t0 = time.time()

    with open(out_dir / "detections.csv", "w", newline="") as fh:
        csv_w = csv.writer(fh)
        csv_w.writerow(["frame", "time_s", "family", "tag_id", "name", "cx", "cy",
                        "side_px", "corners", "decision_margin", "hamming"])
        first = int((args.start_s or 0) * fps)
        last = int(args.end_s * fps) if args.end_s else n - 1
        for idx, frame in video_io.frames(path, color=args.annotate, start_frame=first):
            if idx > last:
                break
            if idx % args.stride:
                continue
            frames_seen += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if args.annotate else frame
            dets = detect_frame(detectors, gray, args.min_margin, args.max_hamming, min_side)
            if dets:
                frames_with_tag += 1
            for d in dets:
                key = tag_key(d)
                per_tag[key] = per_tag.get(key, 0) + 1
                csv_w.writerow([
                    idx, round(idx / fps, 4), d.tag_family.decode(), d.tag_id, names.get(key, ""),
                    round(float(d.center[0]), 1), round(float(d.center[1]), 1),
                    round(side_length(d.corners), 1),
                    json.dumps(np.round(d.corners, 1).tolist()),
                    round(float(d.decision_margin), 1), d.hamming,
                ])
            if writer is not None:
                writer.write(cv2.resize(draw(frame.copy(), dets, names), (w // 2, h // 2)))
            if frames_seen % 200 == 0:
                fh.flush()  # so partial results are visible during long runs
                write_progress(out_dir, idx - first, last - first + 1)
                print(f"   frame {idx}/{n}  ({frames_seen / (time.time() - t0):.1f} fps processed)")

    if writer is not None:
        writer.release()
    write_progress(out_dir, last - first + 1, last - first + 1, done=True)

    summary = {
        "video": str(path), "width": w, "height": h, "fps": round(fps, 2),
        "frames_processed": frames_seen, "frames_with_any_tag": frames_with_tag,
        "pct_frames_with_tag": round(100 * frames_with_tag / max(frames_seen, 1), 1),
        "detections_per_tag": dict(sorted(per_tag.items())),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"   tag seen in {frames_with_tag}/{frames_seen} frames "
          f"({summary['pct_frames_with_tag']}%), per tag: {summary['detections_per_tag']}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="video files or folders")
    p.add_argument("--out", default="output")
    p.add_argument("--families", default=DEFAULT_FAMILIES, help="space-separated AprilTag families")
    p.add_argument("--min-margin", type=float, default=DEFAULT_MIN_MARGIN)
    p.add_argument("--max-hamming", type=int, default=DEFAULT_MAX_HAMMING)
    p.add_argument("--min-side", type=float, default=DEFAULT_MIN_SIDE,
                   help="reject tags smaller than this many px per side (in 4K; scaled for other resolutions)")
    p.add_argument("--decimate", type=float, default=2.0,
                   help="downsample factor for quad detection (1.0 = full res)")
    p.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    p.add_argument("--start-s", type=float, help="only process from this time (s)")
    p.add_argument("--end-s", type=float, help="only process up to this time (s)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--annotate", action="store_true", help="write annotated.mp4 (half res)")
    p.add_argument("--robots", default="robots.json", help='robot name -> list of "family:id" tag keys')
    args = p.parse_args()

    names = load_names(args.robots)
    videos = []
    for inp in map(Path, args.inputs):
        videos += sorted(inp.rglob("*.MP4")) if inp.is_dir() else [inp]

    summaries = [s for v in videos if (s := process_video(v, args, names))]
    if len(summaries) > 1:
        print("\n== comparison")
        for s in summaries:
            print(f"  {Path(s['video']).name:34s} {s['width']}x{s['height']} @ {s['fps']:6.2f}  "
                  f"{s['pct_frames_with_tag']:5.1f}% frames with a tag")


if __name__ == "__main__":
    main()
