"""Robot 6D poses in the WORLD frame, fusing AprilTags and SAM 2 masks.

Chains the two transforms: tag PnP gives the robot in the CAMERA frame
(T_OC), the ChArUco boards give each camera in the WORLD frame (T_WC,
tracks/camera_poses.py), so

    p_world = R_wc @ p_camera + t_wc

Sources, per fix:
  tag      full 6D: PnP position (robot centre behind the tag along the
           viewing ray, as in relative_tracks.py) plus the tag's outward
           normal in world coordinates (the rotation half of the pose).
  sam2     position only, for frames where no tag is readable: the SAM 2 mask
           (segment_robots.py robots.csv) gives the bearing from the box
           centre and the depth from the apparent width, Z = f D / w_px with
           D = 0.0902 m, the enclosure diameter, which a cylinder shows at
           any yaw. Tagged as its own lower-trust source.

Fixes from several cameras at the same synced frame are fused by weighted
mean, and their spread is reported: with a shared frame, cross-camera
POSITION disagreement becomes a direct validation of the board calibration
(before, only distances could be compared).

Usage:
    python tracks/world_tracks.py output/<session>_synced_tags/* \
        --poses rigs/zerog_camera_poses.json --rig rigs/<rig>.json \
        --robots robots_zerog.json [--sam2 output/<cam folder with robots.csv> ...] \
        --out tracks/<session>_world
    python tracks/world_tracks.py --selftest
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tracks"))
from calibrate_from_tags import tag_object_points  # noqa: E402
from relative_tracks import load  # noqa: E402

ENCLOSURE_D = 0.0902
SIZE = (3840, 2160)
WEIGHT = {"tag25h9": 3.0, "tag16h5": 2.0, "sam2": 1.0}


def intrinsics(f, k):
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1.0]])
    return K, np.array([k[0], k[1], 0, 0, 0.0])


def tag_fixes(dets, K, D, objp, offsets):
    """[(frame, robot, p_cam (3,), normal_cam (3,), family, side_px-ish weight)] for one camera."""
    out = []
    for frame, fam, robot, corners in dets:
        ok, rv, tv = cv2.solvePnP(objp[fam], corners, K, D, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            continue
        t = tv.ravel()
        centre = t + offsets[fam] * t / np.linalg.norm(t)
        R, _ = cv2.Rodrigues(rv)
        out.append((frame, robot, centre, R[:, 2].copy(), fam))
    return out


def sam2_fixes(folder, K, fps_ratio=1.0):
    """Position fixes from segment_robots.py output (robots.csv), camera frame."""
    path = Path(folder) / "robots.csv"
    if not path.exists():
        return []
    out = []
    finv = np.linalg.inv(K)
    for r in csv.DictReader(open(path)):
        w_px = float(r["x1"]) - float(r["x0"])
        if w_px < 12:
            continue
        Z = K[0, 0] * ENCLOSURE_D / w_px
        ray = finv @ np.array([float(r["cx"]), float(r["cy"]), 1.0])
        p = ray / ray[2] * Z
        out.append((int(round(int(r["frame"]) * fps_ratio)), r["robot"], p, None, "sam2"))
    return out


def to_world(fixes, pose):
    R, t = np.array(pose["R"]), np.array(pose["t"])
    out = []
    for frame, robot, p, n, fam in fixes:
        out.append((frame, robot, R @ p + t, (R @ n if n is not None else None), fam))
    return out


def fuse(rows):
    """Weighted mean per (frame, robot) + cross-camera spread for the report."""
    groups = defaultdict(list)
    for cam, (frame, robot, p, n, fam) in rows:
        groups[(frame, robot)].append((cam, p, n, fam))
    fused, spreads = [], []
    for (frame, robot), g in sorted(groups.items()):
        w = np.array([WEIGHT[fam] for _, _, _, fam in g])
        P = np.stack([p for _, p, _, _ in g])
        mean = (P * w[:, None]).sum(0) / w.sum()
        normals = [n for _, _, n, _ in g if n is not None]
        nrm = np.mean(normals, axis=0) if normals else None
        if nrm is not None:
            nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        cams = {c for c, _, _, _ in g}
        if len(cams) > 1:
            tag_only = np.stack([p for _, p, _, fam in g if fam != "sam2"]) if \
                any(fam != "sam2" for _, _, _, fam in g) else P
            spreads.append(float(np.linalg.norm(tag_only - tag_only.mean(0), axis=1).max()))
        fused.append((frame, robot, mean, nrm, len(cams), len(g)))
    return fused, np.array(spreads)


def selftest():
    rng = np.random.default_rng(1)
    # 1) world chaining round trip
    for _ in range(5):
        A = rng.normal(size=(3, 3))
        U, _, Vt = np.linalg.svd(A)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        t = rng.uniform(-2, 2, 3)
        p_w = rng.uniform(0, 2, 3)
        p_c = R.T @ (p_w - t)                      # camera sees the world point
        back = to_world([(0, "r", p_c, None, "tag16h5")], {"R": R.tolist(), "t": t.tolist()})[0][2]
        assert np.allclose(back, p_w, atol=1e-9)
    # 2) sam2 depth: project a robot at known Z, recover it from the box width
    K, _ = intrinsics(1270.0, (0, 0))
    for Z in (1.0, 1.8, 2.6):
        w_px = K[0, 0] * ENCLOSURE_D / Z
        cx, cy = 2300.0, 900.0
        row = {"frame": "0", "x0": str(cx - w_px / 2), "x1": str(cx + w_px / 2),
               "cx": str(cx), "cy": str(cy), "robot": "r"}
        import io
        f = io.StringIO("frame,x0,x1,cx,cy,robot\n" + ",".join(row[k] for k in
                        ("frame", "x0", "x1", "cx", "cy", "robot")) + "\n")
        r = list(csv.DictReader(f))[0]
        finv = np.linalg.inv(K)
        ray = finv @ np.array([float(r["cx"]), float(r["cy"]), 1.0])
        p = ray / ray[2] * (K[0, 0] * ENCLOSURE_D / (float(r["x1"]) - float(r["x0"])))
        assert abs(p[2] - Z) < 1e-9 and abs(p[0] - (cx - K[0, 2]) / K[0, 0] * Z) < 1e-9
    print("selftest passed (world chaining and sam2 back-projection)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="synced detection folders (one per camera)")
    ap.add_argument("--poses", help="camera_poses.json (T_WC per camera)")
    ap.add_argument("--rig", help="rig JSON with tag sizes and enclosure dimensions")
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--calib")
    ap.add_argument("--focal", type=float, default=1270.0)
    ap.add_argument("--sam2", nargs="*", default=[], help="folders with robots.csv, named like the camera")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--min-side", type=float, default=20)
    ap.add_argument("--out", default="tracks/world")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return

    poses = json.loads(Path(args.poses).read_text())["cameras"]
    rig = json.loads(Path(args.rig).read_text())["robots"]
    k = (0.0, 0.0)
    if args.calib:
        k = json.loads(Path(args.calib).read_text())["dist_coeffs"][:2]
    K, D = intrinsics(args.focal, k)
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}

    rows = []
    data = load(args.folders, args.robots, args.min_side, args.every)
    for cam, dets in data.items():
        if cam not in poses:
            print(f"warning: no world pose for camera {cam}; skipped")
            continue
        rows += [(cam, fx) for fx in to_world(tag_fixes(dets, K, D, objp, offsets), poses[cam])]
    for folder in args.sam2:
        cam = Path(folder).name.split("_", 1)[1] if "_" in Path(folder).name else Path(folder).name
        if cam not in poses:
            print(f"warning: no world pose for sam2 camera {cam}; skipped")
            continue
        rows += [(cam, fx) for fx in to_world(sam2_fixes(folder, K), poses[cam])]
    fused, spreads = fuse(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "world_tracks.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "robot", "x_m", "y_m", "z_m", "nx", "ny", "nz", "cameras", "fixes"])
        for frame, robot, p, n, ncam, nfix in fused:
            w.writerow([frame, robot, *np.round(p, 4),
                        *(np.round(n, 3) if n is not None else ["", "", ""]), ncam, nfix])
    report = {"fixes": len(rows), "fused_points": len(fused),
              "multi_camera_points": int(len(spreads)),
              "cross_camera_world_spread_m": ({"median": float(np.median(spreads)),
                                               "p95": float(np.percentile(spreads, 95)),
                                               "max": float(spreads.max())} if len(spreads) else None)}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
