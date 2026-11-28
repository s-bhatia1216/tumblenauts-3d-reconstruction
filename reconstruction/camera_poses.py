"""World pose of each camera (T_WC) from ChArUco boards lying on the mattress.

The boards lie flat on the mattress at measured spots, so each board's pose in
the WORLD frame (origin at the declared net corner, x and y along the net
edges, z up from the mattress) is known from the layout file. Detecting a
board in a camera and solving PnP against its world-frame corners gives that
camera's pose directly, however the camera is angled on its rod:

    p_world = R_wc @ p_camera + t_wc        (T_WC, stored in the output)

Layout file (JSON), one entry per board:
    {"boards": [{"name": "B1", "origin_xy_m": [0.30, 0.25], "yaw_deg": 0.0,
                 "squares": [11, 8], "square_m": 0.024, "marker_ratio": 0.75,
                 "legacy": true, "dict": "DICT_4X4_50"}, ...]}
origin_xy_m is the board's lower-left corner on the mattress; yaw_deg rotates
the board about z. Multiple boards and multiple frames are combined into one
robust pose per camera (median translation, chordal-mean rotation).

Usage:
    python tracks/camera_poses.py --video "<camera file>" --name blue_rod \
        --layout rigs/zerog_board_layout.json --calib calib/<lens>.json --focal 1270 \
        --start-s 10 --end-s 40 --out rigs/zerog_camera_poses.json
    python tracks/camera_poses.py --selftest     # synthetic boards, known poses
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))


def make_board(spec):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.get("dict", "DICT_4X4_50")))
    nx, ny = spec.get("squares", [11, 8])
    n_markers = (nx * ny) // 2
    start = spec.get("marker_id_start", 0)  # boards in one scene MUST NOT share marker ids
    ids = np.arange(start, start + n_markers, dtype=np.int32)
    board = cv2.aruco.CharucoBoard((nx, ny), spec["square_m"],
                                   spec.get("marker_ratio", 0.75) * spec["square_m"], d, ids=ids)
    if spec.get("legacy", True):
        board.setLegacyPattern(True)
    return board


def board_world_corners(spec, pps=120):
    """Chessboard (inner) corners of this board in WORLD coordinates (z = 0).

    Convention-free: the corners are located by detecting the board's own
    generated image, so corner ids map to positions ON THE PRINT, and the
    print maps to the world by how it is laid: face up, the lower-left corner
    of the printed chess area at origin_xy_m, the print's reading direction
    along +x, then rotated by yaw_deg about z. (Deriving world points from
    getChessboardCorners instead silently mirrors the board for a face-up
    print; the selftest caught this.)"""
    board = make_board(spec)
    nx, ny = spec.get("squares", [11, 8])
    img = cv2.copyMakeBorder(board.generateImage((nx * pps, ny * pps), marginSize=0),
                             pps, pps, pps, pps, cv2.BORDER_CONSTANT, value=255)
    c, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img)
    n = (nx - 1) * (ny - 1)
    assert ids is not None and len(ids) == n, f"flat self-detection found {0 if ids is None else len(ids)}/{n}"
    px = c.reshape(-1, 2)[np.argsort(ids.ravel())]
    sc = spec["square_m"] / pps
    x = (px[:, 0] - pps) * sc                     # metres right of the print's chess area
    y = (ny * pps - (px[:, 1] - pps)) * sc        # metres up from the print's bottom edge
    yaw = np.radians(spec.get("yaw_deg", 0.0))
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = np.stack([x, y], axis=1) @ R.T + np.array(spec["origin_xy_m"])
    world = np.column_stack([xy, np.full(n, spec.get("z_m", 0.0))])
    return world, board


def detect_frame(gray, boards):
    """All (world_point, image_point) pairs from every board visible in one frame."""
    obj, img = [], []
    dp = cv2.aruco.DetectorParameters()
    dp.minMarkerPerimeterRate = 0.008   # default 0.03 rejects markers under ~29 px on a 4K frame
    dp.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    for world_pts, board in boards:
        det = cv2.aruco.CharucoDetector(board, detectorParams=dp)
        corners, ids, _, _ = det.detectBoard(gray)
        if ids is not None and len(ids) >= 6:
            obj.append(world_pts[ids.ravel()])
            img.append(corners.reshape(-1, 2))
    if not obj:
        return None, None
    return np.concatenate(obj).astype(np.float64), np.concatenate(img).astype(np.float64)


def solve_T_WC(obj, img, K, D):
    """World-from-camera pose and reprojection error, from one frame's pairs."""
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
    R_cw, _ = cv2.Rodrigues(rvec)          # world -> camera
    R_wc = R_cw.T
    t_wc = (-R_cw.T @ tvec).ravel()        # camera origin in world
    return R_wc, t_wc, err, len(obj)


def combine(poses):
    """Robust single pose from many frames: median position, chordal-mean rotation."""
    Rs = np.stack([p[0] for p in poses])
    ts = np.stack([p[1] for p in poses])
    U, _, Vt = np.linalg.svd(Rs.mean(axis=0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    t = np.median(ts, axis=0)
    spread = float(np.linalg.norm(ts - t, axis=1).max()) if len(ts) > 1 else 0.0
    return R, t, spread


def intrinsics(args, size=(3840, 2160)):
    k1 = k2 = 0.0
    f = args.focal
    if args.calib:
        cal = json.loads(Path(args.calib).read_text())
        k1, k2 = cal["dist_coeffs"][:2]
        f = args.focal or cal["K"][0][0]
    K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1.0]])
    return K, np.array([k1, k2, 0, 0, 0.0])


def process_video(path, boards, K, D, start_s, end_s, every_s=1.0):
    import video_io
    poses = []
    _, _, fps, _ = video_io.probe(path)
    step = max(int(round(every_s * fps)), 1)
    first = int((start_s or 0) * fps)
    last = int(end_s * fps) if end_s else None
    nxt = first
    for idx, gray in video_io.frames(path, color=False, start_frame=first):
        if last is not None and idx > last:
            break
        if idx < nxt:
            continue
        nxt = idx + step
        obj, img = detect_frame(np.ascontiguousarray(gray), boards)
        if obj is not None and len(obj) >= 8:
            p = solve_T_WC(obj, img, K, D)
            if p and p[2] < 3.0:  # px; drop frames where detection is poor
                poses.append(p)
    return poses


def selftest():
    """Render boards at known world spots, view them from known camera poses,
    detect, solve, and compare. No footage needed."""
    rng = np.random.default_rng(0)
    # Board sizing, established by this test: from a rod camera ~2.3 m away
    # with f = 1270 px and the mattress foreshortening, markers decode reliably
    # only above ~25 px, which needs ~75 mm markers, i.e. 100 mm squares.
    # 60 mm squares (45 mm markers, ~22 px) fail; the lab board's 24 mm fail by far.
    layout = [{"name": "B1", "origin_xy_m": [0.3, 0.3], "yaw_deg": 0.0, "squares": [5, 4],
               "square_m": 0.100, "marker_ratio": 0.75, "legacy": True, "marker_id_start": 0},
              {"name": "B2", "origin_xy_m": [1.2, 1.2], "yaw_deg": 30.0, "squares": [5, 4],
               "square_m": 0.100, "marker_ratio": 0.75, "legacy": True, "marker_id_start": 10}]
    boards = [board_world_corners(s) for s in layout]
    K = np.array([[1270.0, 0, 1920], [0, 1270.0, 1080], [0, 0, 1]])
    D = np.zeros(5)
    pps = 60  # board image pixels per square
    # ground-truth correspondence local-metric <-> board-image px, found by
    # detecting the flat generated image itself (no frame-convention guessing)
    flats = []
    for spec, (world_pts, board) in zip(layout, boards):
        nx, ny = spec["squares"]
        img0 = cv2.copyMakeBorder(board.generateImage((nx * pps, ny * pps), marginSize=0),
                                  pps, pps, pps, pps, cv2.BORDER_CONSTANT, value=255)
        c0, ids0, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img0)
        assert ids0 is not None and len(ids0) >= 8
        flats.append((img0, c0.reshape(-1, 2), ids0.ravel(), world_pts))
    errs = []
    for trial in range(4):
        cam = np.array([rng.uniform(0.2, 1.8), rng.uniform(-0.3, 0.1), rng.uniform(1.5, 1.9)])
        look = np.array([1.0, 1.0, 0.0]) + rng.uniform(-0.2, 0.2, 3) * [1, 1, 0]
        z = look - cam
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R_wc = np.stack([x, y, z], axis=1)       # camera axes in world
        R_cw = R_wc.T
        rvec, _ = cv2.Rodrigues(R_cw)
        t_cw = (-R_cw @ cam).reshape(3, 1)
        canvas = np.full((2160, 3840), 255, np.uint8)
        for img0, px0, ids0, world_pts in flats:
            proj, _ = cv2.projectPoints(world_pts[ids0], rvec, t_cw, K, D)
            H, _ = cv2.findHomography(px0, proj.reshape(-1, 2))
            assert np.linalg.det(H[:2, :2]) > 0, "world layout mirrors the print"
            warped = cv2.warpPerspective(img0, H, (3840, 2160), borderValue=255)
            canvas = np.minimum(canvas, warped)
        obj, imgp = detect_frame(canvas, boards)
        if obj is None:
            print(f"trial {trial}: boards not detected, skipped")
            continue
        R_est, t_est, err, n = solve_T_WC(obj, imgp, K, D)
        pos_err = np.linalg.norm(t_est - cam)
        ang_err = np.degrees(np.arccos(np.clip((np.trace(R_est @ R_wc.T) - 1) / 2, -1, 1)))
        errs.append((pos_err, ang_err))
        print(f"trial {trial}: {n} corners, reproj {err:.2f} px, position error "
              f"{1000 * pos_err:.1f} mm, angle error {ang_err:.3f} deg")
    assert errs and max(e[0] for e in errs) < 0.02 and max(e[1] for e in errs) < 0.5, "selftest failed"
    print("selftest passed")


# ---------------------------------------------------------------- apriltag anchors
def tag_frames(video, family, want_ids, f_px, k, start_s, end_s, every_s=2.0, size=(3840, 2160),
               min_margin=40.0):
    """Median camera-frame pose of each static mattress AprilTag over the window."""
    import video_io
    from pupil_apriltags import Detector
    det = Detector(families=family, nthreads=4, quad_decimate=1.0)
    K = np.array([[f_px, 0, size[0] / 2], [0, f_px, size[1] / 2], [0, 0, 1.0]])
    D = np.array([k[0], k[1], 0, 0, 0.0])
    centres = {i: [] for i in want_ids}
    _, _, fps, _ = video_io.probe(video)
    step = max(int(round(every_s * fps)), 1)
    first = int((start_s or 0) * fps)
    last = int(end_s * fps) if end_s else None
    nxt = first
    for idx, gray in video_io.frames(video, color=False, start_frame=first):
        if last is not None and idx > last:
            break
        if idx < nxt:
            continue
        nxt = idx + step
        for tag in det.detect(np.ascontiguousarray(gray)):
            if tag.tag_id not in want_ids or tag.decision_margin < min_margin:
                continue
            centres[tag.tag_id].append(tag)
    out = {}
    for i in want_ids:
        if not centres[i]:
            continue
        cs, ns = [], []
        for tag in centres[i]:
            s2 = 1.0  # unit square; scaled by --tag-size afterwards
            obj = np.array([[-s2, -s2, 0], [s2, -s2, 0], [s2, s2, 0], [-s2, s2, 0]], float) / 2
            ok, rv, tv = cv2.solvePnP(obj, tag.corners.astype(np.float64), K, D, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rv)
            cs.append(tv.ravel())
            ns.append(R[:, 2])
        if cs:
            n = np.mean(ns, axis=0)
            out[i] = {"centre_unit": np.median(np.stack(cs), axis=0), "normal": n / np.linalg.norm(n),
                      "frames": len(cs)}
    return out


def auto_frame_T_WC(video, family, id0, id1, tag_size_m, f_px, k, start_s, end_s, min_margin=40.0):
    """T_WC from two flat tags with NO measured positions: world origin at tag id0's
    centre, z along its face normal (up off the mattress), x toward tag id1.
    Every camera that sees both tags lands in the same frame by construction;
    scale comes from the printed tag size."""
    tags = tag_frames(video, family, (id0, id1), f_px, k, start_s, end_s, min_margin=min_margin)
    if id0 not in tags or id1 not in tags:
        return None, tags
    c0 = tags[id0]["centre_unit"] * tag_size_m
    c1 = tags[id1]["centre_unit"] * tag_size_m
    z = tags[id0]["normal"]
    if z[2] > 0:          # world up = the tag's outward normal, which points toward
        z = -z            # the cameras above, i.e. against the camera's +z view axis
    d = c1 - c0
    x = d - (d @ z) * z
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])          # rows: world axes in camera coordinates
    t = -R @ c0
    return {"R": R.tolist(), "t": t.tolist(),
            "tag_pair_distance_m": float(np.linalg.norm(d)),
            "frames": min(tags[id0]["frames"], tags[id1]["frames"])}, tags


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--name", help="camera name for the output entry")
    ap.add_argument("--layout", help="board layout JSON (world positions of the boards)")
    ap.add_argument("--calib", help="lens JSON for k1, k2")
    ap.add_argument("--focal", type=float, default=1270.0)
    ap.add_argument("--start-s", type=float, default=0.0)
    ap.add_argument("--end-s", type=float)
    ap.add_argument("--out", default="rigs/camera_poses.json")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--auto-frame", action="store_true",
                    help="world frame from two flat AprilTags instead of a measured layout")
    ap.add_argument("--tag-family", default="tag36h11")
    ap.add_argument("--tag-ids", nargs=2, type=int, default=[0, 1], metavar=("ID0", "ID1"))
    ap.add_argument("--tag-size", type=float, default=0.185,
                    help="printed tag side, metres, straight across the black square")
    ap.add_argument("--min-margin", type=float, default=40.0,
                    help="min AprilTag decision margin; lower to ~25 for dim footage")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.auto_frame:
        k = (0.0, 0.0)
        if args.calib:
            k = json.loads(Path(args.calib).read_text())["dist_coeffs"][:2]
        entry, tags = auto_frame_T_WC(args.video, args.tag_family, *args.tag_ids, args.tag_size,
                                      args.focal, k, args.start_s, args.end_s,
                                      min_margin=args.min_margin)
        if entry is None:
            raise SystemExit(f"tags seen: { {i: t['frames'] for i, t in tags.items()} }; need both of {args.tag_ids}")
        out = Path(args.out)
        data = json.loads(out.read_text()) if out.exists() else {
            "convention": "p_world = R @ p_camera + t", "cameras": {}}
        data.setdefault("world_frame", f"origin at {args.tag_family}:{args.tag_ids[0]} centre, "
                        f"x toward {args.tag_family}:{args.tag_ids[1]}, z up off the mattress; "
                        f"tag size {args.tag_size} m")
        data["cameras"][args.name] = entry
        out.write_text(json.dumps(data, indent=2))
        print(f"{args.name}: {entry['frames']} frames, camera at "
              f"{np.round(entry['t'], 3)} m, tag pair distance {entry['tag_pair_distance_m']:.4f} m -> {out}")
        return
    layout = json.loads(Path(args.layout).read_text())["boards"]
    boards = [board_world_corners(s) for s in layout]
    K, D = intrinsics(args)
    poses = process_video(args.video, boards, K, D, args.start_s, args.end_s)
    if not poses:
        raise SystemExit("no usable board detections; check layout, lens and window")
    R, t, spread = combine(poses)
    out = Path(args.out)
    data = json.loads(out.read_text()) if out.exists() else {"convention": "p_world = R @ p_camera + t",
                                                             "cameras": {}}
    data["cameras"][args.name] = {"R": R.tolist(), "t": t.tolist(),
                                  "frames": len(poses),
                                  "reproj_px_mean": round(float(np.mean([p[2] for p in poses])), 3),
                                  "translation_spread_m": round(spread, 4)}
    out.write_text(json.dumps(data, indent=2))
    print(f"{args.name}: {len(poses)} frames, camera at {np.round(t, 3)} m, "
          f"spread {1000 * spread:.0f} mm -> {out}")


if __name__ == "__main__":
    main()
