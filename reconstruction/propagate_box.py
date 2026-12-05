"""Propagate a human-drawn box through time with SAM 2, forward and backward.

The web app lets a person draw a box around a robot that the tag detector
never read. This turns that one box into a 2D track: SAM 2 is prompted with
the box at the seed frame, then with the previous mask (inflated box +
centroid) frame by frame, forward for --forward-s and backward for
--backward-s, with the same continuity gate as segment_robots.py coast mode
(IoU >= 0.25, area ratio within 0.35-2.8) and the optional SAM 3 drift gate.

Frames are decoded at 1080p: SAM 2 resizes to 1024 px anyway, and centroid
precision at 1080p (1 px = 2 px in 4K) is far below the ray error. The
backward pass decodes a reversed clip with ffmpeg so no frame buffer is
needed. Rows are written in 4K pixel coordinates.

Output: <out>/<id>.csv in robots.csv schema (source = human for the seed
frame, prop otherwise) plus <out>/<id>.json (seed, parameters, counts).
reconstruction/tracks2d.py merges every prop CSV into the camera's tracks.

Usage:
    python reconstruction/propagate_box.py --video <file> --cam blue_rod --frame 47400 \
        --box 1800 900 1900 1020 --robot "Dora (Z5)" --forward-s 8 --backward-s 4 \
        --out output/p01_multicam/prop/blue_rod --id 1796328322018
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
from segment_robots import largest_component, sam3_verify, OVERSIZE_PX  # noqa: E402
import video_io  # noqa: E402

W4K, H4K = 3840, 2160
PW, PH = 1920, 1080
FPS = 50.0
S = PW / W4K


def decode(video, first_frame, n_frames, reverse):
    """Yield (source_frame, bgr 1080p) for n_frames from first_frame, optionally reversed."""
    # -t bounds the INPUT so the reverse filter buffers only this clip (1080p)
    vf = f"scale={PW}:{PH}" + (",reverse" if reverse else "")
    cmd = [video_io.FFMPEG, "-v", "error", "-hwaccel", "videotoolbox",
           "-ss", f"{first_frame / FPS:.4f}", "-t", f"{(n_frames - 0.5) / FPS:.4f}", "-i", str(video),
           "-vf", vf, "-frames:v", str(n_frames), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=PW * PH * 3 * 4)
    i = 0
    try:
        while True:
            buf = proc.stdout.read(PW * PH * 3)
            if len(buf) < PW * PH * 3:
                break
            src = (first_frame + n_frames - 1 - i) if reverse else (first_frame + i)
            yield src, np.frombuffer(buf, np.uint8).reshape(PH, PW, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


class Propagator:
    def __init__(self, args):
        from ultralytics.models.sam import SAM2Predictor
        model_path = ROOT / "models" / args.model
        self.pred = SAM2Predictor(overrides=dict(
            model=str(model_path if model_path.exists() else args.model),
            task="segment", mode="predict", imgsz=1024, device=args.device, verbose=False, save=False))
        self.sam3 = None
        if args.sam3:
            from ultralytics.models.sam import SAM3SemanticPredictor
            self.sam3 = SAM3SemanticPredictor(overrides=dict(
                model=args.sam3, task="segment", mode="predict", conf=0.5,
                device=args.device, verbose=False, save=False))
        self.args = args
        self.rows = []
        self.ref_area = 1

    def sam2(self, frame, box, points):
        self.pred.set_image(frame)
        kw = {"bboxes": [box]}
        if points:
            kw.update(points=[points], labels=[[1] * len(points)])
        res = self.pred(**kw)[0]
        self.pred.reset_image()
        if res.masks is None or len(res.masks.data) == 0:
            return None, 0
        mask = res.masks.data[0].cpu().numpy() > 0
        if mask.shape != (PH, PW):
            mask = cv2.resize(mask.astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST) > 0
        mask = largest_component(mask)
        return mask, int(mask.sum())

    def record(self, src, mask, area, source):
        ys, xs = np.nonzero(mask)
        self.rows.append([src, round(src / FPS, 4), self.args.robot, "",
                          int(xs.min() / S), int(ys.min() / S), int(xs.max() / S), int(ys.max() / S),
                          int(area / (S * S)), round(float(xs.mean() / S), 1),
                          round(float(ys.mean() / S), 1), "", source])

    def seed(self, frame, box4k):
        box = [v * S for v in box4k]
        mask, area = self.sam2(frame, box, [[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]])
        if mask is None or area == 0:
            return None
        self.ref_area = area
        return mask, area

    def step(self, frame, prev):
        """One coast step from the previous (mask, area); None = track ends."""
        ys, xs = np.nonzero(prev[0])
        mx, my = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
        hw, hh = 0.65 * (xs.max() - xs.min() + 10), 0.65 * (ys.max() - ys.min() + 10)
        box = [max(mx - hw, 0), max(my - hh, 0), min(mx + hw, PW - 1), min(my + hh, PH - 1)]
        mask, area = self.sam2(frame, box, [[float(xs.mean()), float(ys.mean())]])
        if self.sam3 is not None and (mask is None or area == 0
                                      or area > max(OVERSIZE_PX * S * S, 2.2 * self.ref_area)):
            hit = sam3_verify(self.sam3, frame, box, 280, "small cylindrical robot")
            if hit is None:
                return None
            mask, area = self.sam2(hit, [[(hit[0] + hit[2]) / 2, (hit[1] + hit[3]) / 2]])
            if mask is None or not 0.25 * self.ref_area < area < 4.0 * self.ref_area:
                return None
        if mask is None or area == 0:
            return None
        inter = int((mask & prev[0]).sum())
        iou = inter / (area + prev[1] - inter + 1e-9)
        if iou < 0.25 or not 0.35 < area / prev[1] < 2.8:
            return None
        return mask, area

    def run_direction(self, video, seed_frame, seed_state, seconds, step, reverse):
        n = int(round(seconds * FPS))
        if n <= 0:
            return 0, False
        first = seed_frame - n if reverse else seed_frame + 1
        if first < 0:
            n, first = seed_frame, 0
        prev, done, stopped = seed_state, 0, False
        for src, frame in decode(video, first, n, reverse):
            if (src - seed_frame) % step:
                continue
            nxt = self.step(frame, prev)
            if nxt is None:
                stopped = True
                break
            self.record(src, nxt[0], nxt[1], "prop")
            prev = nxt
            done += 1
            if done % 25 == 0:
                print(f"   {'back' if reverse else 'fwd'} {done} frames", flush=True)
        return done, stopped


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--cam", required=True)
    ap.add_argument("--frame", type=int, required=True, help="seed source frame (50 fps)")
    ap.add_argument("--box", type=float, nargs=4, required=True, help="x0 y0 x1 y1 in 4K px")
    ap.add_argument("--robot", required=True)
    ap.add_argument("--forward-s", type=float, default=8.0)
    ap.add_argument("--backward-s", type=float, default=4.0)
    ap.add_argument("--step", type=int, default=2, help="source-frame step (2 = 25 Hz)")
    ap.add_argument("--model", default="sam2.1_b.pt")
    ap.add_argument("--sam3", default="", help="SAM 3 weights for the drift gate")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", required=True)
    args = ap.parse_args()

    t0 = time.time()
    video = Path(args.video)
    P = Propagator(args)
    seed_state = None
    for src, frame in decode(video, args.frame, 1, False):
        seed_state = P.seed(frame, args.box)
    if seed_state is None:
        raise SystemExit("seed box produced no mask")
    P.record(args.frame, seed_state[0], seed_state[1], "human")
    n_f, stop_f = P.run_direction(video, args.frame, seed_state, args.forward_s, args.step, False)
    n_b, stop_b = P.run_direction(video, args.frame, seed_state, args.backward_s, args.step, True)

    P.rows.sort(key=lambda r: r[0])
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.id}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "time_s", "robot", "tags", "x0", "y0", "x1", "y1",
                    "area_px", "cx", "cy", "sam_score", "source"])
        w.writerows(P.rows)
    info = {"id": args.id, "cam": args.cam, "robot": args.robot, "seed_frame": args.frame,
            "seed_box": args.box, "forward_frames": n_f, "backward_frames": n_b,
            "stopped_forward": stop_f, "stopped_backward": stop_b,
            "first_frame": P.rows[0][0], "last_frame": P.rows[-1][0],
            "seconds": round(time.time() - t0, 1)}
    (out_dir / f"{args.id}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
