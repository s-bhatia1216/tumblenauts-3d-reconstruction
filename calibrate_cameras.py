"""Calibrate a camera's lens (intrinsics) from a video of the ChArUco board.

Usage:
    python calibrate_cameras.py calib_black_floor.MP4 --name black_floor --square-mm 24.0
    python calibrate_cameras.py VIDEO --name X --start 190 --end 205     # only part of a video

Steps:
1. Finds where the board is in view with a fast keyframe pass (about 1 frame
   per second), then detects it at full resolution every
   --step frames inside those stretches (or only in --start/--end, if given).
2. Picks a varied subset of views: at most one per (position in frame, board
   size, board tilt) bucket, preferring views with more corners.
3. Fits two lens models, OpenCV "rational" (pinhole + k1..k6) and "fisheye"
   (equidistant, k1..k4), holds out every 4th view, and keeps the model with
   the lower held-out reprojection error.
4. Writes calib/<name>.json with K, distortion, model, errors and a coverage map,
   and prints warnings if the frame edges are not covered or the error is high.

Board defaults match the lab board: 11x8 squares, DICT_4X4, legacy pattern,
marker = 0.75 x square. --square-mm only sets real-world scale (needed later for
metric 3D); intrinsics do not depend on it.

Capture checklist (per camera, same resolution/fps/FOV/dewarp as the session):
- Board taped flat to something rigid, good light, no motion blur.
- Nothing between the board and the lens - netting over the board's corners
  biases them and was the main error source in the 2026-09-29 footage.
- 30-60 s, board 0.3-1 m from the lens.
- Tilt the board ~45 deg left/right/up/down, and move it into all four corners
  and along every edge of the frame - the wide lens distorts most there.
"""

import argparse
import json
import re
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

import video_io

GRID = (8, 6)  # coverage grid over the image (cols, rows)


def make_board(squares, ratio, legacy):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard(tuple(squares), 1.0, ratio, d)
    board.setLegacyPattern(legacy)
    return board


def locate(path, board, min_markers=4, pad_s=1.0, merge_s=2.0):
    """Fast pass: decode keyframes only (~1 per second, full resolution so a
    distant board is still found) and return (start_s, end_s) windows where
    board markers are visible."""
    sw, sh, _, _ = video_io.probe(path)
    cmd = [video_io.FFMPEG, "-hide_banner", "-skip_frame", "nokey", "-i", str(path),
           "-vf", "showinfo", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    times = []
    reader = threading.Thread(target=lambda: times.extend(
        float(m.group(1)) for line in proc.stderr
        if (m := re.search(rb"pts_time:([\d.]+)", line))), daemon=True)
    reader.start()
    detector = cv2.aruco.ArucoDetector(board.getDictionary(), cv2.aruco.DetectorParameters())
    counts = []
    duration = video_io.probe(path)[3] / video_io.probe(path)[2]
    with tqdm(total=int(duration), desc="   locate board", unit="s") as bar:
        while True:
            buf = proc.stdout.read(sw * sh)
            if len(buf) < sw * sh:
                break
            _, ids, _ = detector.detectMarkers(np.frombuffer(buf, np.uint8).reshape(sh, sw))
            counts.append(0 if ids is None else len(ids))
            bar.update(1)
    proc.wait()
    reader.join(timeout=5)
    hits = [t for t, c in zip(times, counts) if c >= min_markers]
    windows = []
    for t in hits:
        if windows and t - windows[-1][1] <= merge_s:
            windows[-1][1] = t
        else:
            windows.append([t, t])
    return [(max(a - pad_s, 0), b + pad_s) for a, b in windows]


def scan(path, board, step, windows, min_corners):
    """Full-resolution ChArUco detection every `step` frames inside each window."""
    detector = cv2.aruco.CharucoDetector(board)
    _, _, fps, _ = video_io.probe(path)
    spans = [(int(a * fps), int(b * fps)) for a, b in windows]
    views = []
    with tqdm(total=sum((b - a) // step + 1 for a, b in spans), desc="   detect board", unit="fr") as bar:
        for first, last in spans:
            for idx, gray in video_io.frames(path, start_frame=first):
                if idx > last:
                    break
                if (idx - first) % step:
                    continue
                corners, ids, _, _ = detector.detectBoard(gray)
                if ids is not None and len(ids) >= min_corners:
                    views.append((idx, ids.ravel().copy(), corners.reshape(-1, 2).copy()))
                bar.update(1)
                bar.set_postfix(views=len(views))
    return views


def select_views(views, board, size, max_views, per_bucket=3):
    """Keep the best few views per (frame cell, board size, tilt) bucket."""
    w, h = size
    obj = board.getChessboardCorners()
    buckets = {}
    for v in views:
        _, ids, pts = v
        c = pts.mean(0)
        cell = (min(int(c[0] / w * 4), 3), min(int(c[1] / h * 3), 2))
        span = np.ptp(pts, 0).max() / max(w, h)
        size_bin = min(int(span * 5), 4)
        # tilt: foreshortening = anisotropy of the board-to-image mapping
        H, _ = cv2.findHomography(obj[ids][:, :2], pts)
        if H is None:
            tilt_bin = 0
        else:
            s = np.linalg.svd(H[:2, :2] / H[2, 2], compute_uv=False)
            tilt_bin = min(int(np.log(s[0] / s[1]) * 6), 3)
        buckets.setdefault((cell, size_bin, tilt_bin), []).append(v)
    # within a bucket, take the views with most corners, spread out in time
    picked = []
    for group in buckets.values():
        group = sorted(group, key=lambda v: -len(v[1]))
        kept = []
        for v in group:
            if all(abs(v[0] - k[0]) > 30 for k in kept):
                kept.append(v)
            if len(kept) == per_bucket:
                break
        picked += kept
    chosen = sorted(picked, key=lambda v: -len(v[1]))[:max_views]
    return sorted(chosen, key=lambda v: v[0])


def coverage(views, size):
    w, h = size
    cells = np.zeros(GRID[::-1], int)
    for _, _, pts in views:
        gx = np.clip((pts[:, 0] / w * GRID[0]).astype(int), 0, GRID[0] - 1)
        gy = np.clip((pts[:, 1] / h * GRID[1]).astype(int), 0, GRID[1] - 1)
        np.add.at(cells, (gy, gx), 1)
    return cells


def fit(model, obj, img, size):
    w, h = size
    K0 = np.array([[w / 2.5, 0, w / 2], [0, w / 2.5, h / 2], [0, 0, 1.0]])
    if model == "fisheye":
        o = [x.reshape(1, -1, 3).astype(np.float64) for x in obj]  # fisheye wants (1, N, 3)
        p = [x.reshape(1, -1, 2).astype(np.float64) for x in img]
        rms, K, D, _, _ = cv2.fisheye.calibrate(
            o, p, size, K0, np.zeros((4, 1)),
            flags=cv2.CALIB_RECOMPUTE_EXTRINSIC | cv2.CALIB_FIX_SKEW | cv2.CALIB_USE_INTRINSIC_GUESS,
            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-10))
    else:
        rms, K, D, _, _ = cv2.calibrateCamera(
            [x.astype(np.float32) for x in obj], [x.astype(np.float32) for x in img], size, K0, None,
            flags=cv2.CALIB_RATIONAL_MODEL | cv2.CALIB_USE_INTRINSIC_GUESS)
    return float(rms), K, D


def reproj_error(model, K, D, obj, img):
    errs = []
    for o, p in zip(obj, img):
        o64, p64 = o.reshape(-1, 3).astype(np.float64), p.reshape(-1, 2).astype(np.float64)
        if model == "fisheye":
            und = cv2.fisheye.undistortPoints(p64.reshape(1, -1, 2), K, D).reshape(-1, 2)
            ok, rv, tv = cv2.solvePnP(o64, und, np.eye(3), None)
            proj, _ = cv2.fisheye.projectPoints(o64.reshape(1, -1, 3), rv, tv, K, D)
        else:
            ok, rv, tv = cv2.solvePnP(o64, p64, K, D)
            proj, _ = cv2.projectPoints(o64, rv, tv, K, D)
        errs.append(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p64) ** 2, axis=1))))
    return float(np.mean(errs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--name", required=True, help="camera name, used for the output file")
    p.add_argument("--out", default="calib")
    p.add_argument("--squares", type=int, nargs=2, default=[11, 8])
    p.add_argument("--marker-ratio", type=float, default=0.75)
    p.add_argument("--no-legacy", action="store_true", help="board uses the new OpenCV pattern")
    p.add_argument("--square-mm", type=float, help="measured square size (for metric scale)")
    p.add_argument("--step", type=int, default=6, help="check every Nth frame")
    p.add_argument("--start", type=float, help="seconds")
    p.add_argument("--end", type=float, help="seconds")
    p.add_argument("--min-corners", type=int, default=20)
    p.add_argument("--max-views", type=int, default=80)
    p.add_argument("--model", choices=["auto", "rational", "fisheye"], default="auto")
    args = p.parse_args()

    board = make_board(args.squares, args.marker_ratio, not args.no_legacy)
    w, h, fps, _ = video_io.probe(args.video)
    size = (w, h)
    print(f"{args.name}: scanning {Path(args.video).name} ({w}x{h} @ {fps:.2f})")
    if args.start is not None or args.end is not None:
        windows = [(args.start or 0, args.end or 1e9)]
    else:
        windows = locate(args.video, board)
        print(f"   board visible in {len(windows)} stretch(es), "
              f"{sum(b - a for a, b in windows):.0f} s total: "
              + ", ".join(f"{a:.0f}-{b:.0f}s" for a, b in windows))
    if not windows:
        raise SystemExit("no board found in the video")
    views = scan(args.video, board, args.step, windows, args.min_corners)
    if len(views) < 8:
        raise SystemExit(f"only {len(views)} board views found - need a proper calibration capture")
    chosen = select_views(views, board, size, args.max_views)
    print(f"   {len(views)} board views, {len(chosen)} selected for calibration")

    corners3d = board.getChessboardCorners()
    obj = [corners3d[ids] for _, ids, _ in chosen]
    img = [pts for _, _, pts in chosen]
    train = [i for i in range(len(chosen)) if i % 4 != 3]
    test = [i for i in range(len(chosen)) if i % 4 == 3]

    results = {}
    for model in (["rational", "fisheye"] if args.model == "auto" else [args.model]):
        try:
            _, Kt, Dt = fit(model, [obj[i] for i in train], [img[i] for i in train], size)
            holdout = reproj_error(model, Kt, Dt, [obj[i] for i in test], [img[i] for i in test])
            rms, K, D = fit(model, obj, img, size)
            results[model] = dict(rms=rms, holdout=holdout, K=K, D=D)
            print(f"   {model:8s} rms {rms:.3f}px  held-out {holdout:.3f}px  f {K[0, 0]:.0f}px  "
                  f"c ({K[0, 2]:.0f}, {K[1, 2]:.0f})")
        except cv2.error as e:
            print(f"   {model:8s} failed: {str(e).strip().splitlines()[-1]}")
    if not results:
        raise SystemExit("calibration failed for every model")
    best = min(results, key=lambda m: results[m]["holdout"])
    r = results[best]

    cells = coverage(chosen, size)
    cov = float((cells > 0).mean())
    edge = np.concatenate([cells[0], cells[-1], cells[:, 0], cells[:, -1]])
    warnings = []
    if cov < 0.7:
        warnings.append(f"board covered only {cov:.0%} of the frame")
    if (edge == 0).mean() > 0.3:
        warnings.append("frame edges/corners poorly covered - distortion there is extrapolated")
    if r["holdout"] > 1.0:
        warnings.append(f"held-out error {r['holdout']:.2f}px is high (aim for < 0.5px)")

    out = {
        "camera": args.name, "video": str(args.video), "image_size": [w, h], "fps": fps,
        "model": best, "K": r["K"].tolist(), "dist_coeffs": r["D"].ravel().tolist(),
        "rms_px": r["rms"], "holdout_rms_px": r["holdout"],
        "views_found": len(views), "views_used": len(chosen), "coverage_8x6": cells.tolist(),
        "board": {"squares": args.squares, "dictionary": "DICT_4X4_50", "legacy_pattern": not args.no_legacy,
                  "marker_ratio": args.marker_ratio, "square_mm": args.square_mm},
        "all_models": {m: {"rms_px": v["rms"], "holdout_rms_px": v["holdout"]} for m, v in results.items()},
        "warnings": warnings,
    }
    Path(args.out).mkdir(exist_ok=True)
    out_path = Path(args.out) / f"{args.name}.json"
    out_path.write_text(json.dumps(out, indent=2))

    print(f"   best model: {best} (held-out {r['holdout']:.3f}px), frame coverage {cov:.0%}")
    for row in cells:
        print("     " + " ".join("#" if x > 20 else "+" if x else "." for x in row))
    for wmsg in warnings:
        print(f"   WARNING: {wmsg}")
    print(f"   wrote {out_path}")


if __name__ == "__main__":
    main()
