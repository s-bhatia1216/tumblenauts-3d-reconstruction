"""Calibrate a camera's lens from the robots' own AprilTags (no board needed).

Every tag detection is a small planar target of known size:
  - tag25h9 (underside): flat square, --big-tag-mm per side.
  - tag16h5 (side): printed square wrapped around the cylindrical enclosure.
    Its four corners stay coplanar, forming a rectangle whose horizontal side
    is the chord of the wrapped width, so it is still a valid planar target.

Works on any footage with tags, including the ZeroG flight, as long as the
camera mode (resolution, fps, FOV, stabilization off) matches.

Usage:
    python calibrate_from_tags.py output/2026-10-15_blue_rod/detections.csv --name 2026-10-15_blue_rod

Steps: pick a varied subset of detections (spread over the frame, sizes and
times), fit OpenCV's pinhole + radial model, drop views with high reprojection
error and refit, then refit on random halves to check that the result is
stable. Writes calib/<name>.json.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

TAG_CORNERS = np.float32([[-1, 1], [1, 1], [1, -1], [-1, -1]])  # pupil_apriltags corner order
GRID = (8, 6)


def tag_object_points(family, small_mm, big_mm, enclosure_d_mm, small_measured_along_curve):
    """3D corners (mm) in the tag's own plane, in pupil_apriltags corner order."""
    if family == "tag25h9":
        w = h = big_mm
    else:
        h = small_mm
        if small_measured_along_curve:  # arc length -> chord around the cylinder
            r = enclosure_d_mm / 2
            w = 2 * r * np.sin(small_mm / (2 * r))
        else:
            w = small_mm
    return np.float32([[x * w / 2, y * h / 2, 0] for x, y in TAG_CORNERS])


def load(csv_path, robots_json, min_side):
    known = {t for tags in json.loads(Path(robots_json).read_text()).values() for t in tags}
    views = []
    with open(csv_path) as fh:
        for r in csv.DictReader(fh):
            key = f"{r['family']}:{r['tag_id']}"
            if key in known and float(r["side_px"]) >= min_side:
                views.append((int(r["frame"]), r["family"], np.float32(json.loads(r["corners"]))))
    return views


def select(views, size, max_views, seed=0):
    """Spread views over frame cells, tag sizes and families, then time."""
    w, h = size
    rng = np.random.default_rng(seed)
    buckets = {}
    for v in views:
        c = v[2].mean(0)
        side = np.linalg.norm(v[2][0] - v[2][1])
        key = (min(int(c[0] / w * GRID[0]), GRID[0] - 1), min(int(c[1] / h * GRID[1]), GRID[1] - 1),
               min(int(np.log2(max(side, 16) / 16)), 3), v[1])
        buckets.setdefault(key, []).append(v)
    # round-robin over buckets so sparse regions of the frame are not drowned out
    groups = [list(rng.permutation(len(g))) for g in buckets.values()]
    lists = list(buckets.values())
    chosen = []
    while len(chosen) < max_views and any(groups):
        for g, idx in zip(lists, groups):
            if idx and len(chosen) < max_views:
                chosen.append(g[idx.pop()])
    return chosen


def fit(obj, img, size, model):
    w, h = size
    K0 = np.array([[w / 2.5, 0, w / 2], [0, w / 2.5, h / 2], [0, 0, 1.0]])
    # Small 4-point targets cannot pin down every parameter, so use the usual
    # action-camera constraints: square pixels, principal point at the image
    # centre, radial k1, k2 only. Only f, k1, k2 are estimated.
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_ASPECT_RATIO
             | cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_FIX_K3)
    if model == "rational":
        flags = (flags & ~cv2.CALIB_FIX_K3) | cv2.CALIB_RATIONAL_MODEL
    rms, K, D, rv, tv = cv2.calibrateCamera(obj, img, size, K0, None, flags=flags,
                                            criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9))
    errs = []
    for o, p, r, t in zip(obj, img, rv, tv):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - p.reshape(-1, 2)) ** 2, 1)))))
    return rms, K, D.ravel(), np.array(errs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detections", help="detections.csv from detect_tags.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="calib")
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--small-tag-mm", type=float, default=38.4)
    ap.add_argument("--big-tag-mm", type=float, default=59.2)
    ap.add_argument("--enclosure-d-mm", type=float, default=90.2)
    ap.add_argument("--small-tag-along-curve", action="store_true",
                    help="side-tag width was measured along the curve, not straight across")
    ap.add_argument("--min-side", type=float, default=30, help="ignore tags smaller than this (px)")
    ap.add_argument("--max-views", type=int, default=4000)
    ap.add_argument("--model", choices=["radial", "rational"], default="radial")
    ap.add_argument("--width", type=int, default=3840)
    ap.add_argument("--height", type=int, default=2160)
    args = ap.parse_args()

    size = (args.width, args.height)
    views = load(args.detections, args.robots, args.min_side)
    if len(views) < 50:
        raise SystemExit(f"only {len(views)} usable tag views")
    chosen = select(views, size, args.max_views)
    objp = {f: tag_object_points(f, args.small_tag_mm, args.big_tag_mm, args.enclosure_d_mm,
                                 args.small_tag_along_curve) for f in ("tag16h5", "tag25h9")}
    obj = [objp[f] for _, f, _ in chosen]
    img = [c.reshape(-1, 1, 2) for _, _, c in chosen]
    print(f"{args.name}: {len(views)} usable tag views, {len(chosen)} selected "
          f"({sum(f == 'tag25h9' for _, f, _ in chosen)} underside)")

    rms, K, D, errs = fit(obj, img, size, args.model)
    keep = errs < max(3 * np.median(errs), 1.0)
    obj = [o for o, k in zip(obj, keep) if k]
    img = [p for p, k in zip(img, keep) if k]
    chosen = [c for c, k in zip(chosen, keep) if k]
    rms, K, D, errs = fit(obj, img, size, args.model)
    print(f"   after dropping {int((~keep).sum())} outlier views: rms {rms:.3f}px, f {K[0, 0]:.1f}px, "
          f"k1 {D[0]:+.4f}, k2 {D[1]:+.4f}")

    # Stability: refit on random halves; small spread = well-determined calibration.
    rng = np.random.default_rng(1)
    fs, cxs, cys, k1s = [], [], [], []
    for _ in range(5):
        idx = rng.permutation(len(obj))[:len(obj) // 2]
        _, Kb, Db, _ = fit([obj[i] for i in idx], [img[i] for i in idx], size, args.model)
        fs.append(Kb[0, 0]); cxs.append(Kb[0, 2]); cys.append(Kb[1, 2]); k1s.append(Db[0])
    stab = {"f_std_px": float(np.std(fs)), "cx_std_px": float(np.std(cxs)), "cy_std_px": float(np.std(cys)),
            "k1_std": float(np.std(k1s))}
    print(f"   stability over 5 half-sample refits: f ±{stab['f_std_px']:.1f}px, k1 ±{stab['k1_std']:.4f}")

    w, h = size
    cells = np.zeros(GRID[::-1], int)
    for _, _, c in chosen:
        m = c.mean(0)
        cells[min(int(m[1] / h * GRID[1]), GRID[1] - 1), min(int(m[0] / w * GRID[0]), GRID[0] - 1)] += 1
    print("   coverage (tag centres, 8x6 grid):")
    for row in cells:
        print("     " + " ".join("#" if x > 20 else "+" if x else "." for x in row))

    out = {
        "camera": args.name, "source": "robot AprilTags", "detections": str(args.detections),
        "image_size": [w, h], "model": f"opencv pinhole, {args.model} distortion, zero tangential, square pixels, principal point at image centre",
        "K": K.tolist(), "dist_coeffs": D.tolist(), "rms_px": float(rms),
        "views_used": len(obj), "outliers_dropped": int((~keep).sum()), "stability": stab,
        "coverage_8x6": cells.tolist(),
        "tags": {"small_mm": args.small_tag_mm, "small_measured_along_curve": args.small_tag_along_curve,
                 "big_mm": args.big_tag_mm, "enclosure_d_mm": args.enclosure_d_mm},
    }
    Path(args.out).mkdir(exist_ok=True)
    (Path(args.out) / f"{args.name}.json").write_text(json.dumps(out, indent=2))
    print(f"   wrote {Path(args.out) / (args.name + '.json')}")


if __name__ == "__main__":
    main()
