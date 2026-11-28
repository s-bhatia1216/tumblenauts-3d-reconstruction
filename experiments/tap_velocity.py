"""Experiment: track points on a robot with a TAP model and estimate its image velocity.

Seeds points on the robot's AprilTag (centre + corners) and body in the first
window frame where a tag is detected, tracks them with TAPNext++ (online) or
BootsTAPIR (offline), then:
  - scores tracked tag points against detected tag positions (the tags act as
    ground truth wherever they are read),
  - measures how well tracking bridges frames where no tag is read,
  - computes a smoothed robot image velocity (px/s, full-res pixels) and
    compares it with velocity from detected tag centres.

Velocities are in image pixels, not metres: metric velocity needs calibrated,
triangulated 3D (pending).

Usage:
    python experiments/tap_velocity.py SYNCED_VIDEO --robot "Robot 7" --start 17280 --frames 900 --model tapnextpp
    tail -f output/<video>_tap/<model>/log.txt        # progress bars

Outputs in output/<video>_tap/<model>/: metrics.json, tracks.npz,
velocity.csv, speed.png, overlay.mp4 (crop with tracks and velocity arrows).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.signal import savgol_filter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reconstruction"))
import video_io  # noqa: E402

TAG_CORNERS = np.float32([[-1, 1], [1, 1], [1, -1], [-1, -1]])  # pupil_apriltags corner order
# Seed points in tag units: tag centre, corners pulled 30% inward (stay on the tag),
# and body points above / beside the side tag (see segment_robots.PROMPTS).
TAG_SEEDS = [(0, 0), (-0.7, 0.7), (0.7, 0.7), (0.7, -0.7), (-0.7, -0.7)]
BODY_SEEDS = [(0, 2.5), (0, 4.5), (-2, 1.5), (2, 1.5)]
MODELS_DIR = Path(__file__).resolve().parent.parent / "models" / "tap"


def load_robot_detections(csv_path, robot, robots_json, start, n):
    tags = set(json.loads(Path(robots_json).read_text())[robot])
    by_frame = {}
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            f = int(r["frame"])
            key = f"{r['family']}:{r['tag_id']}"
            if start <= f < start + n and key in tags:
                by_frame.setdefault(f - start, []).append(
                    (key, np.float32(json.loads(r["corners"])), float(r["side_px"])))
    return by_frame


def square_crop(by_frame, w, h, extent=7.0):
    """Square crop covering every tag centre in the window plus `extent` tag sides."""
    centres = np.array([c.mean(0) for dets in by_frame.values() for _, c, _ in dets])
    side = float(np.median([s for dets in by_frame.values() for _, _, s in dets]))
    lo = centres.min(0) - extent * side
    hi = centres.max(0) + extent * side
    size = int(min(max(hi - lo), h, w))
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(cx - size / 2, 0, w - size))
    y0 = int(np.clip(cy - size / 2, 0, h - size))
    return x0, y0, size


def seed_points(dets):
    """Query points (full-res xy) from the first frame's detections of the robot's tags."""
    key, corners, _ = dets[0]
    if not key.startswith("tag16h5"):  # body seeds assume a side tag
        body = []
    else:
        body = BODY_SEEDS
    H = cv2.getPerspectiveTransform(TAG_CORNERS, corners)
    pts = cv2.perspectiveTransform(np.float32(TAG_SEEDS + body).reshape(-1, 1, 2), H).reshape(-1, 2)
    roles = ["tag_centre"] + ["tag_corner"] * 4 + ["body"] * len(body)
    return key, pts, roles


def run_tapnextpp(frames, queries_xy, log):
    from tapnet.tapnextpp.votsp2026.model import TAPNextPP
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = TAPNextPP.from_checkpoint(MODELS_DIR / "tapnextpp_ckpt.pt", device=dev, input_resolution=256)
    T, Q = len(frames), len(queries_xy)
    tracks = np.zeros((Q, T, 2), np.float32)
    vis = np.zeros((Q, T), bool)
    state = None
    for t in tqdm(range(T), desc="TAPNext++ tracking", unit="fr", file=log, mininterval=2):
        bgr = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        pos, v, state = model.track_frame(bgr, query_points_xy=queries_xy if state is None else None, state=state)
        tracks[:, t], vis[:, t] = pos, v
    return tracks, vis


def run_bootstapir(frames, queries_xy, log, res=256):
    from tapnet.torch import tapir_model
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = tapir_model.TAPIR(pyramid_level=1)
    model.load_state_dict(torch.load(MODELS_DIR / "bootstapir_checkpoint_v2.pt", map_location="cpu"))
    model = model.to(dev).eval()
    T, S = len(frames), frames.shape[1]
    small = np.stack([cv2.resize(f, (res, res), interpolation=cv2.INTER_AREA)
                      for f in tqdm(frames, desc="BootsTAPIR resize", unit="fr", file=log, mininterval=2)])
    video = torch.tensor(small, device=dev).float() / 255 * 2 - 1
    q = np.zeros((len(queries_xy), 3), np.float32)  # [t, y, x] in model pixels, query at t=0
    q[:, 1] = queries_xy[:, 1] * res / S
    q[:, 2] = queries_xy[:, 0] * res / S
    print("BootsTAPIR: tracking whole window in one pass (no per-frame progress)", file=log, flush=True)
    t0 = time.time()
    with torch.no_grad():
        out = model(video[None], torch.tensor(q, device=dev)[None])
    print(f"BootsTAPIR: done in {time.time() - t0:.0f}s", file=log, flush=True)
    tracks = out["tracks"][0].cpu().numpy() * S / res  # [Q, T, 2] xy
    occ, dist = out["occlusion"][0], out["expected_dist"][0]
    vis = ((1 - torch.sigmoid(occ)) * (1 - torch.sigmoid(dist)) > 0.5).cpu().numpy()
    return tracks, vis


def velocity(xy, valid, fps, window=11):
    """Savitzky-Golay velocity (px/s) over runs of valid samples; NaN elsewhere."""
    v = np.full_like(xy, np.nan)
    idx = np.flatnonzero(valid)
    if len(idx) == 0:
        return v
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for r in runs:
        if len(r) >= window:
            v[r] = savgol_filter(xy[r], window, 2, deriv=1, axis=0) * fps
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--robot", required=True)
    ap.add_argument("--start", type=int, required=True, help="first frame of the window")
    ap.add_argument("--frames", type=int, default=900)
    ap.add_argument("--model", choices=["tapnextpp", "bootstapir"], default="tapnextpp")
    ap.add_argument("--detections", help="default: output/<video stem>/detections.csv")
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--crop-res", type=int, default=512, help="crop is resized to this before tracking")
    args = ap.parse_args()

    video = Path(args.video)
    det_csv = Path(args.detections or f"output/{video.stem}/detections.csv")
    out = Path("output") / f"{video.stem}_tap" / args.model
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.txt", "w", buffering=1)
    print(f"progress: tail -f {out / 'log.txt'}")

    w, h, fps, _ = video_io.probe(video)
    by_frame = load_robot_detections(det_csv, args.robot, args.robots, args.start, args.frames)
    if not by_frame:
        raise SystemExit("robot has no detections in this window")
    x0, y0, size = square_crop(by_frame, w, h)
    scale = args.crop_res / size
    print(f"window {args.start}+{args.frames}, crop {size}px at ({x0},{y0}) -> {args.crop_res}px", file=log)

    frames = np.zeros((args.frames, args.crop_res, args.crop_res, 3), np.uint8)
    bar = tqdm(total=args.frames, desc="decode", unit="fr", file=log, mininterval=2)
    for idx, f in video_io.frames(video, color=True, start_frame=args.start):
        t = idx - args.start
        if t >= args.frames:
            break
        crop = f[y0:y0 + size, x0:x0 + size]
        frames[t] = cv2.cvtColor(cv2.resize(crop, (args.crop_res, args.crop_res), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2RGB)
        bar.update()
    bar.close()

    # Queries are seeded at t=0, so trim the window to start at the first detection.
    t_seed = min(by_frame)
    frames = frames[t_seed:]
    by_frame = {t - t_seed: d for t, d in by_frame.items() if t >= t_seed}
    seed_key, seeds_full, roles = seed_points(by_frame[0])
    seeds = (seeds_full - [x0, y0]) * scale
    print(f"seeded {len(seeds)} points on {seed_key} at window frame {t_seed}", file=log)

    run = run_tapnextpp if args.model == "tapnextpp" else run_bootstapir
    t0 = time.time()
    tracks, vis = run(frames, seeds, log)
    track_s = time.time() - t0
    T = len(frames)
    tracks_full = tracks / scale + [x0, y0]  # back to full-res pixels

    # --- accuracy vs. detected tag (same tag ID only) ---
    errs, vis_when_tag = [], []
    tag_centre = np.full((T, 2), np.nan)
    for t, dets in by_frame.items():
        for key, corners, _ in dets:
            if key == seed_key:
                c = corners.mean(0)
                tag_centre[t] = c
                errs.append(float(np.linalg.norm(tracks_full[0, t] - c)))
                vis_when_tag.append(bool(vis[0, t]))
    errs = np.array(errs)
    side = float(np.median([s for d in by_frame.values() for _, _, s in d]))

    # --- gap bridging: frames with no tag of this robot read ---
    any_tag = np.zeros(T, bool)
    any_tag[list(by_frame)] = True
    any_visible = vis.any(0)
    gap = ~any_tag

    # --- velocity: robot point = mean of visible tracked points; tag = detected centre ---
    robot_xy = np.array([tracks_full[vis[:, t], t].mean(0) if vis[:, t].any() else [np.nan, np.nan]
                         for t in range(T)])
    v_tap = velocity(robot_xy, ~np.isnan(robot_xy[:, 0]), fps)
    tag_valid = ~np.isnan(tag_centre[:, 0])
    v_tag = velocity(tag_centre, tag_valid, fps)
    both = ~np.isnan(v_tap[:, 0]) & ~np.isnan(v_tag[:, 0])
    s_tap, s_tag = np.linalg.norm(v_tap, axis=1), np.linalg.norm(v_tag, axis=1)

    metrics = {
        "video": str(video), "robot": args.robot, "model": args.model,
        "window_frames": [args.start + t_seed, args.start + t_seed + T], "fps": fps,
        "crop": {"x0": x0, "y0": y0, "size_px": size, "resized_to": args.crop_res},
        "seed_tag": seed_key, "n_points": int(len(seeds)), "median_tag_side_px": side,
        "tracking_seconds": round(track_s, 1), "tracking_fps": round(T / track_s, 2),
        "tag_point_error_px": {
            "n_frames": int(len(errs)),
            "median": float(np.median(errs)), "p90": float(np.percentile(errs, 90)),
            "within_0.5_tag_side_pct": float((errs < 0.5 * side).mean() * 100),
            "within_1_tag_side_pct": float((errs < side).mean() * 100),
        },
        "tag_point_predicted_visible_when_tag_read_pct": float(np.mean(vis_when_tag) * 100),
        "frames_without_tag": int(gap.sum()),
        "frames_without_tag_but_tracked_pct": float(any_visible[gap].mean() * 100) if gap.any() else None,
        "frames_with_velocity_pct": {"tap": float((~np.isnan(v_tap[:, 0])).mean() * 100),
                                     "tags": float((~np.isnan(v_tag[:, 0])).mean() * 100)},
        "velocity_vs_tag": {
            "n_frames": int(both.sum()),
            "speed_corr": float(np.corrcoef(s_tap[both], s_tag[both])[0, 1]) if both.sum() > 2 else None,
            "vector_rmse_px_s": float(np.sqrt(np.mean(np.sum((v_tap[both] - v_tag[both]) ** 2, 1)))) if both.any() else None,
            "median_tag_speed_px_s": float(np.median(s_tag[both])) if both.any() else None,
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out / "tracks.npz", tracks_full=tracks_full, visible=vis, roles=np.array(roles),
                        tag_centre=tag_centre, v_tap=v_tap, v_tag=v_tag, frame0=args.start + t_seed)
    with open(out / "velocity.csv", "w", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["frame", "time_s", "tap_vx", "tap_vy", "tap_speed", "tag_vx", "tag_vy", "tag_speed", "tag_read"])
        for t in range(T):
            cw.writerow([args.start + t_seed + t, round((args.start + t_seed + t) / fps, 4),
                         *np.round(v_tap[t], 2), round(float(s_tap[t]), 2),
                         *np.round(v_tag[t], 2), round(float(s_tag[t]), 2), int(any_tag[t])])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tt = (np.arange(T) + args.start + t_seed) / fps
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(tt, s_tap, lw=1.4, label=f"{args.model} (mean of tracked points)")
    ax.plot(tt, s_tag, lw=1.4, alpha=0.8, label="detected tag centre")
    for t in np.flatnonzero(gap):
        ax.axvspan(tt[t], tt[t] + 1 / fps, color="0.85", lw=0)
    ax.set_xlabel("time on synced timeline (s)")
    ax.set_ylabel("image speed (px/s, 4K)")
    ax.set_title(f"{args.robot}, {video.stem}: grey = no tag read")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(out / "speed.png", dpi=130)

    writer = video_io.H264Writer(out / "overlay.mp4", fps, (args.crop_res, args.crop_res))
    for t in tqdm(range(T), desc="render overlay", unit="fr", file=log, mininterval=2):
        im = cv2.cvtColor(frames[t], cv2.COLOR_RGB2BGR)
        if not np.isnan(tag_centre[t, 0]):
            c = ((tag_centre[t] - [x0, y0]) * scale).astype(int)
            cv2.drawMarker(im, tuple(c), (255, 255, 255), cv2.MARKER_SQUARE, 14, 2)
        for q in range(len(seeds)):
            if vis[q, t]:
                p = (tracks[q, t]).astype(int)
                col = (0, 220, 255) if roles[q] != "body" else (255, 120, 0)
                cv2.circle(im, tuple(p), 4, col, -1)
        if not np.isnan(v_tap[t, 0]):
            p0 = ((robot_xy[t] - [x0, y0]) * scale)
            p1 = p0 + v_tap[t] * scale * 0.25  # arrow = displacement over 0.25 s
            cv2.arrowedLine(im, tuple(p0.astype(int)), tuple(p1.astype(int)), (0, 0, 255), 3, tipLength=0.25)
        cv2.putText(im, f"t={tt[t]:.2f}s {'TAG' if any_tag[t] else 'no tag'}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(im)
    writer.release()
    print("DONE", file=log)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
