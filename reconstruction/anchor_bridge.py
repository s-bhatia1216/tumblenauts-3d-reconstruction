"""World pose of every rig camera from bridged AprilTag anchors.

The rod cameras see the two flat mattress tags (ids 0, 1) that define the
world frame; the floor cameras cannot (grazing angle), but they see upright
anchor tags that the rod cameras ALSO see. So:

  1. Each rod-camera frame containing both tags 0 and 1 yields that camera's
     T_WC (same construction as camera_poses.auto_frame_T_WC: origin at tag 0's
     centre, x toward tag 1's centre, z up off the mattress).
  2. In those same frames, every other visible anchor tag's PnP pose is pushed
     through T_WC, giving its four corners in WORLD coordinates. Medians over
     frames and over both rod cameras give one world model of the upright tags.
  3. Each floor-camera frame is solved by PnP against the world corners of
     whatever bridged tags it sees; per-frame poses are combined robustly.

Input: detection JSONs written by the flight anchor-detection pass
(output/flight_anchors/<camera>__<stem>.json: per-frame per-id pixel corners).
Files are grouped into session halves by recording order per camera.

Usage:
    python tracks/anchor_bridge.py --detections output/flight_anchors \
        --tag-size 0.182 --focal 1270 --out rigs/vej02_camera_poses.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camera_poses import combine  # noqa: E402

ROD_CAMS = ("blue_rod", "pink_rod")
FRAME_IDS = (0, 1)  # flat mattress tags that define the world frame


def intrinsics(f_px, k1=0.0, k2=0.0, size=(3840, 2160)):
    K = np.array([[f_px, 0, size[0] / 2], [0, f_px, size[1] / 2], [0, 0, 1.0]])
    return K, np.array([k1, k2, 0, 0, 0.0])


def tag_pose(corners_px, tag_size_m, K, D):
    """Tag -> camera pose from one detection (same corner convention as
    camera_poses.tag_frames: obj = (-s,-s),(s,-s),(s,s),(-s,s) at z=0)."""
    s2 = tag_size_m / 2
    obj = np.array([[-s2, -s2, 0], [s2, -s2, 0], [s2, s2, 0], [-s2, s2, 0]], float)
    ok, rv, tv = cv2.solvePnP(obj, np.float64(corners_px), K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rv)
    return R, tv.ravel(), obj


def frame_T_WC(dets, tag_size_m, K, D):
    """T_WC (R rows = world axes in camera coords; p_w = R @ p_c + t) from one
    frame that contains both frame tags, or None."""
    if not all(i in dets for i in FRAME_IDS):
        return None
    p0 = tag_pose(dets[FRAME_IDS[0]]["corners"], tag_size_m, K, D)
    p1 = tag_pose(dets[FRAME_IDS[1]]["corners"], tag_size_m, K, D)
    if p0 is None or p1 is None:
        return None
    (R0, c0, _), (_, c1, _) = p0, p1
    z = R0[:, 2]
    if z[2] > 0:  # world up points toward the cameras, i.e. -z in camera coords
        z = -z
    d = c1 - c0
    x = d - (d @ z) * z
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        return None
    x = x / nx
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ c0, float(np.linalg.norm(d))


def bridge_tags(rod_files, tag_size_m, K, D):
    """World corners of every non-frame tag, via per-frame rod-camera T_WC."""
    world_corners = defaultdict(list)   # id -> [4x3 per observation]
    rod_poses = defaultdict(list)       # camera -> [(R, t, err_pair)]
    pair_d = []
    for path in rod_files:
        data = json.loads(path.read_text())
        cam = data["camera"]
        for dets in data["frames"].values():
            dets = {int(k): v for k, v in dets.items()}
            twc = frame_T_WC(dets, tag_size_m, K, D)
            if twc is None:
                continue
            R_wc, t_wc, d01 = twc
            pair_d.append(d01)
            rod_poses[cam].append((R_wc, t_wc, 0.0, 0))
            for tid, det in dets.items():
                if tid in FRAME_IDS:
                    continue
                p = tag_pose(det["corners"], tag_size_m, K, D)
                if p is None:
                    continue
                R_ct, t_ct, obj = p
                cam_pts = (R_ct @ obj.T).T + t_ct
                world_corners[tid].append((R_wc @ cam_pts.T).T + t_wc)
    tags = {}
    for tid, obs in world_corners.items():
        obs = np.stack(obs)                      # n x 4 x 3
        med = np.median(obs, axis=0)
        spread = float(np.linalg.norm(obs - med, axis=2).mean())
        side = float(np.mean([np.linalg.norm(med[i] - med[(i + 1) % 4]) for i in range(4)]))
        tags[tid] = {"corners_w": med, "n_obs": len(obs), "spread_m": spread, "side_m": side}
    return tags, rod_poses, pair_d


def solve_floor(path, tags_w, K, D, max_reproj_px=6.0):
    """Per-frame PnP of one floor camera against bridged world tag corners."""
    data = json.loads(path.read_text())
    poses, used_ids = [], set()
    for dets in data["frames"].values():
        obj, img = [], []
        for tid, det in dets.items():
            tid = int(tid)
            if tid in tags_w:
                obj.append(tags_w[tid]["corners_w"])
                img.append(np.float64(det["corners"]))
                used_ids.add(tid)
        if len(obj) < 1:
            continue
        obj = np.concatenate(obj)
        img = np.concatenate(img)
        if len(obj) < 8:            # require at least two tags for a stable pose
            continue
        ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            continue
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())
        if err > max_reproj_px:
            continue
        R_cw, _ = cv2.Rodrigues(rv)
        poses.append((R_cw.T, (-R_cw.T @ tv).ravel(), err, len(obj)))
    return data["camera"], poses, sorted(used_ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", default="output/flight_anchors")
    ap.add_argument("--tag-size", type=float, default=0.182)
    ap.add_argument("--focal", type=float, default=1270.0)
    ap.add_argument("--k1", type=float, default=0.0)
    ap.add_argument("--k2", type=float, default=0.0)
    ap.add_argument("--out", default="rigs/vej02_camera_poses.json")
    args = ap.parse_args()
    K, D = intrinsics(args.focal, args.k1, args.k2)

    files = sorted(Path(args.detections).glob("*.json"))
    by_cam = defaultdict(list)
    for f in files:
        by_cam[f.stem.split("__")[0]].append(f)   # recording order = sorted stems
    n_halves = max(len(v) for v in by_cam.values())

    result = {"convention": "p_world = R @ p_camera + t",
              "world_frame": f"origin at tag36h11:0 centre, x toward tag36h11:1, z up; "
                             f"tag size {args.tag_size} m", "halves": {}}
    for h in range(n_halves):
        rod_files = [by_cam[c][h] for c in ROD_CAMS if len(by_cam[c]) > h]
        if not rod_files:
            continue
        tags_w, rod_poses, pair_d = bridge_tags(rod_files, args.tag_size, K, D)
        half = {"cameras": {}, "bridged_tags": {}, "tag01_distance_m": {
            "median": float(np.median(pair_d)), "p95": float(np.percentile(pair_d, 95)),
            "n": len(pair_d)}}
        for tid, t in sorted(tags_w.items()):
            half["bridged_tags"][str(tid)] = {
                "centre_w": np.mean(t["corners_w"], axis=0).round(4).tolist(),
                "corners_w": t["corners_w"].round(4).tolist(),
                "n_obs": t["n_obs"], "spread_m": round(t["spread_m"], 4),
                "side_m": round(t["side_m"], 4)}
        for cam, poses in rod_poses.items():
            R, t, spread = combine(poses)
            half["cameras"][cam] = {"R": R.tolist(), "t": t.round(4).tolist(),
                                    "frames": len(poses), "spread_m": round(spread, 4),
                                    "solved_from": "tags 0+1 direct"}
        for cam in sorted(by_cam):
            if cam in ROD_CAMS or len(by_cam[cam]) <= h:
                continue
            name, poses, used = solve_floor(by_cam[cam][h], tags_w, K, D)
            if not poses:
                half["cameras"][name] = {"error": "no usable frames", "tags_seen": used}
                continue
            R, t, spread = combine(poses)
            half["cameras"][name] = {
                "R": R.tolist(), "t": t.round(4).tolist(), "frames": len(poses),
                "spread_m": round(spread, 4),
                "reproj_px_mean": round(float(np.mean([p[2] for p in poses])), 2),
                "solved_from": f"bridged tags {used}"}
        result["halves"][f"half{h + 1}"] = half

    Path(args.out).write_text(json.dumps(result, indent=2))
    for hname, half in result["halves"].items():
        print(f"== {hname}: tag0-1 distance {half['tag01_distance_m']['median']:.4f} m "
              f"({half['tag01_distance_m']['n']} frames)")
        for tid, t in half["bridged_tags"].items():
            print(f"   tag {tid}: centre {np.round(t['centre_w'], 3).tolist()} m, "
                  f"side {t['side_m']*1000:.0f} mm, {t['n_obs']} obs, spread {t['spread_m']*100:.1f} cm")
        for cam, p in half["cameras"].items():
            if "error" in p:
                print(f"   {cam}: FAILED ({p['error']}; saw {p['tags_seen']})")
            else:
                extra = f", reproj {p['reproj_px_mean']} px" if "reproj_px_mean" in p else ""
                print(f"   {cam}: {p['frames']} frames, at {np.round(p['t'], 3).tolist()} m, "
                      f"spread {p['spread_m']*100:.1f} cm{extra}  [{p['solved_from']}]")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
