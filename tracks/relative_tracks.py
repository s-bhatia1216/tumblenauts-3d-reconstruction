"""3D robot tracks in each camera's own frame, and a measured error bound.

The failure set depends on distances between robots, which can be measured in
any single camera's 3D frame without knowing where the cameras are. For each
synced frame, every tag detection gives a metric tag pose (PnP with the lens
model and the measured tag size); the robot centre sits behind the tag along
the viewing ray. Each camera then gives its own distance between every pair of
robots it sees.

Error bound without ground truth: when two cameras see the same pair at the
same instant, their two distance measurements must agree. Their difference
has variance 2*sigma^2 for independent per-camera errors, so
    sigma_d ~= std(d_A - d_B) / sqrt(2)
and quantiles of |d_A - d_B| / sqrt(2) give the distance-error bound.

The focal length is checked the same way: it is swept and the value that
minimises cross-camera disagreement is reported.

Usage:
    python tracks/relative_tracks.py output/2026-09-29_* --rig rigs/2026-10-15_arena.json \
        --calib calib/osmo_action6_4k60_PROVISIONAL.json --every 5 --out tracks/2026-09-29
Writes <out>/per_camera_tracks.csv, <out>/pair_distances.csv, <out>/error_bound.json.
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from calibrate_from_tags import tag_object_points  # noqa: E402


def load(folders, robots_json, min_side, every, min_tag_frames=3):
    """{camera: [(frame, family, robot, corners)]} using known tags only."""
    t2r = {t: r for r, tags in json.loads(Path(robots_json).read_text()).items() for t in tags}
    data = {}
    for folder in map(Path, folders):
        rows = list(csv.DictReader(open(folder / "detections.csv")))
        counts = Counter(f"{r['family']}:{r['tag_id']}" for r in rows)
        keep = []
        for r in rows:
            key = f"{r['family']}:{r['tag_id']}"
            f = int(r["instant"]) if "instant" in r else int(r["frame"])  # synced instants if present
            if key in t2r and counts[key] >= min_tag_frames and float(r["side_px"]) >= min_side and f % every == 0:
                keep.append((f, r["family"], t2r[key], np.float64(json.loads(r["corners"]))))
        data[folder.name.split("_", 1)[1] if "_" in folder.name else folder.name] = keep
    return data


def robot_positions(dets, f, k, objp, offsets, size=(3840, 2160)):
    """{(frame, robot): centre (3,)} in this camera's frame, averaging its visible tags."""
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]])
    D = np.array([k[0], k[1], 0, 0, 0], float)
    acc = defaultdict(list)
    for frame, fam, robot, corners in dets:
        ok, rv, tv = cv2.solvePnP(objp[fam], corners, K, D, flags=cv2.SOLVEPNP_IPPE)
        if ok:
            t = tv.ravel()
            acc[(frame, robot)].append(t + offsets[fam] * t / np.linalg.norm(t))
    return {k_: np.mean(v, axis=0) for k_, v in acc.items()}


def pair_distances(pos):
    by_frame = defaultdict(dict)
    for (frame, robot), p in pos.items():
        by_frame[frame][robot] = p
    out = {}
    for frame, rp in by_frame.items():
        for a, b in combinations(sorted(rp), 2):
            out[(frame, a, b)] = float(np.linalg.norm(rp[a] - rp[b]))
    return out


def disagreement(dists):
    """Per-camera-normalised differences |d_A - d_B| / sqrt(2) for the same pair and frame."""
    cams = list(dists)
    diffs, rel = [], []
    for a, b in combinations(cams, 2):
        for key in dists[a].keys() & dists[b].keys():
            da, db = dists[a][key], dists[b][key]
            diffs.append((da - db) / np.sqrt(2))
            rel.append((da - db) / ((da + db) / 2) / np.sqrt(2))
    return np.array(diffs), np.array(rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="synced detection folders (frame N = same instant in all)")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--every", type=int, default=5, help="use every Nth frame")
    ap.add_argument("--min-side", type=float, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rig = json.loads(Path(args.rig).read_text())["robots"]
    cal = json.loads(Path(args.calib).read_text())
    f_cal, k_cal = cal["K"][0][0], cal["dist_coeffs"][:2]
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    # tag on the side wall -> centre is one radius behind; underside tag -> half the height
    offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}

    data = load(args.folders, args.robots, args.min_side, args.every)
    print("detections used: " + ", ".join(f"{c} {len(v)}" for c, v in data.items()))

    # 1) focal-length sweep: the value where cameras agree on pair distances
    sweep = {}
    for f in tqdm(np.arange(1150, 2001, 50), desc="focal sweep", unit="f"):
        d = {c: pair_distances(robot_positions(v, f, k_cal, objp, offsets)) for c, v in data.items()}
        diffs, rel = disagreement(d)
        sweep[float(f)] = {"n": int(len(diffs)), "rms_m": float(np.sqrt(np.mean(diffs ** 2))),
                           "median_abs_m": float(np.median(np.abs(diffs)))}
    f_best = min(sweep, key=lambda f: sweep[f]["rms_m"])
    print("focal sweep (per-camera pair-distance error, m):")
    for f, v in sweep.items():
        mark = "  <- best" if f == f_best else ("  <- provisional calib" if abs(f - f_cal) < 25 else "")
        print(f"   f {f:6.0f}px  rms {v['rms_m']:.3f}  median {v['median_abs_m']:.3f}  (n={v['n']}){mark}")

    # 2) tracks and error bound at the chosen focal length
    f_use = f_best
    pos = {c: robot_positions(v, f_use, k_cal, objp, offsets) for c, v in data.items()}
    dists = {c: pair_distances(p) for c, p in pos.items()}
    diffs, rel = disagreement(dists)
    a = np.abs(diffs)
    bound = {
        "focal_px_used": f_use, "focal_px_provisional": f_cal, "distortion_k1_k2": k_cal,
        "pair_comparisons": int(len(diffs)),
        "pair_distance_error_m": {"sigma": float(np.std(diffs)), "bias": float(np.mean(diffs)),
                                  "median_abs": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                                  "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))},
        "pair_distance_relative_error": {"sigma": float(np.std(rel)), "p95": float(np.percentile(np.abs(rel), 95))},
        "focal_sweep": sweep,
        "method": "cross-camera agreement of robot-robot distances at the same synced frame; "
                  "per-camera error = difference / sqrt(2)",
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "error_bound.json").write_text(json.dumps(bound, indent=2))
    with open(out / "per_camera_tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["camera", "frame", "robot", "x_m", "y_m", "z_m"])
        for c, p in pos.items():
            for (frame, robot), v in sorted(p.items()):
                w.writerow([c, frame, robot, *np.round(v, 4)])
    with open(out / "pair_distances.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["camera", "frame", "robot_a", "robot_b", "distance_m"])
        for c, d in dists.items():
            for (frame, ra, rb), v in sorted(d.items()):
                w.writerow([c, frame, ra, rb, round(v, 4)])
    e = bound["pair_distance_error_m"]
    print(f"\nat f = {f_use:.0f}px: per-camera robot-robot distance error over {len(diffs)} comparisons:")
    print(f"   sigma {e['sigma']:.3f} m, median {e['median_abs']:.3f} m, p95 {e['p95']:.3f} m, p99 {e['p99']:.3f} m, "
          f"relative sigma {bound['pair_distance_relative_error']['sigma']:.1%}")
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
