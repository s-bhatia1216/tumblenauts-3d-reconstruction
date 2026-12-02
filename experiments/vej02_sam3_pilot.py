"""SAM 3 text-prompt pilot on the frames where SAM 2 coast-mode drifts.

The dense segmentation's failure mode is known: every oversized junk mask is
source=coast — the tag-free box propagation sliding off the robot onto an
orange flight suit or the netting (p13/p15, 73+54+77 junk rows). SAM 3 takes
concept (text) prompts, so instead of propagating a box blindly it can be
asked for "the robots" fresh in every frame and matched back to tracks.

This pilot does NOT touch the canonical segmentation tree. It takes the worst
coast-drift frames plus a clean tag-anchored frame from each window, runs
SAM 3 with a text prompt, and writes side-by-side PNGs:
  red   = the shipped SAM 2 mask bbox (robots.csv)
  green = SAM 3 concept detections with scores

Weights are gated: request access at https://huggingface.co/facebook/sam3
(free, Meta approval), download sam3.pt, put it at models/sam3.pt.

Pilot findings (2026-12-01, sam3.pt on mps):
  - full 4K frame at any imgsz: unusable (0 det at conf .25, or 80-130 junk
    boxes at conf .1; "waffle"/"checkered" wording latches onto the anchor
    tag sheets, which look more like the prompt than the robots do).
  - 560 px crop around a position prior, prompt "small cylindrical robot":
    finds a plainly visible robot at 0.98 conf with a tighter box than the
    SAM 2 coast mask (crop_p07_contact_annotated.png), and correctly returns
    NOTHING where coast drift grew a mask onto the ceiling after the robot
    left (crop_drift_Midnight.png). Heavily netted/blurred robots are still
    missed (crop_clean_Frozen.png).
  -> integration candidate: keep tag-prompted SAM 2; in coast mode, verify
    each propagated box with a SAM 3 crop query - re-ground on a hit,
    drop the track on a miss (instead of letting the mask grow). Touching
    the canonical dense tree with this needs an explicit go-ahead.

Usage:
    python experiments/vej02_sam3_pilot.py                      # auto-picked frames
    python experiments/vej02_sam3_pilot.py --prompt "waffle-textured cylinder robot"
    python experiments/vej02_sam3_pilot.py --device cpu         # if mps misbehaves
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
FOOTAGE = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka"}
WINDOWS = ["p13_blue_rod", "p15_blue_rod", "p13_pink_rod"]  # known coast-drift cases
JUNK_AREA = 40_000  # px^2; the robot is a few thousand at rod-cam range
OUT = REPO / "output/sam3_pilot"


def pick_frames(win, n_junk=3):
    """(frame, [rows]) for the n worst coast masks + one clean tag frame."""
    sub = next(d for d in (REPO / "output/vej02_dense" / win).iterdir() if d.is_dir())
    rows = list(csv.DictReader(open(sub / "robots.csv")))
    by_frame = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame"])].append(r)
    junk = sorted((r for r in rows if float(r["area_px"]) > JUNK_AREA and r["source"] == "coast"),
                  key=lambda r: -float(r["area_px"]))
    frames, seen = [], set()
    for r in junk:
        f = int(r["frame"])
        if f not in seen:
            frames.append(("coast drift", f))
            seen.add(f)
        if len(frames) == n_junk:
            break
    clean = next((int(r["frame"]) for r in rows if r["source"] == "tag"), None)
    if clean is not None:
        frames.append(("clean tag", clean))
    video = FOOTAGE / FOLDERS[win.split("_", 1)[1]] / f"{sub.name}.MP4"
    return video, frames, by_frame


def grab(video, frame):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read frame {frame} of {video}")
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=str(REPO / "models/sam3.pt"))
    ap.add_argument("--prompt", nargs="+", default=["small cylindrical robot"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()

    if not Path(args.weights).exists():
        sys.exit(f"{args.weights} not found.\nSAM 3 weights are gated: request access at "
                 "https://huggingface.co/facebook/sam3 (free), download sam3.pt, and place "
                 "it at models/sam3.pt. Everything else is already installed.")

    from ultralytics.models.sam import SAM3SemanticPredictor
    predictor = SAM3SemanticPredictor(overrides={
        "conf": args.conf, "task": "segment", "mode": "predict",
        "model": args.weights, "device": args.device, "save": False, "verbose": False})

    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    for win in WINDOWS:
        video, frames, by_frame = pick_frames(win)
        for kind, f in frames:
            img = grab(video, f)
            predictor.set_image(img[:, :, ::-1])  # BGR -> RGB
            res = predictor(text=args.prompt)[0]
            vis = img.copy()
            n3 = 0
            if res.boxes is not None:
                for b, s in zip(res.boxes.xyxy.cpu().numpy(),
                                res.boxes.conf.cpu().numpy()):
                    x0, y0, x1, y1 = b.astype(int)
                    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 200, 0), 8)
                    cv2.putText(vis, f"sam3 {s:.2f}", (x0, y0 - 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 200, 0), 5, cv2.LINE_AA)
                    n3 += 1
            for r in by_frame.get(f, []):
                x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 230), 8)
                cv2.putText(vis, f"sam2 {r['robot'].split(' ')[0]} ({r['source']})",
                            (x0, y1 + 55), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 230), 5,
                            cv2.LINE_AA)
            out = OUT / f"{win}_f{f}_{kind.replace(' ', '-')}.png"
            cv2.imwrite(str(out), cv2.resize(vis, (1920, 1080)))
            row = {"window": win, "frame": f, "kind": kind, "sam3_detections": n3,
                   "sam2_rows": len(by_frame.get(f, [])), "png": str(out.relative_to(REPO))}
            report.append(row)
            print(f"{win} f{f} [{kind}]: sam3 {n3} det, sam2 {row['sam2_rows']} rows -> {out.name}",
                  flush=True)

    (OUT / "report.json").write_text(json.dumps(
        {"prompt": args.prompt, "conf": args.conf, "frames": report}, indent=1))
    print(f"-> {OUT}/report.json")


if __name__ == "__main__":
    main()
