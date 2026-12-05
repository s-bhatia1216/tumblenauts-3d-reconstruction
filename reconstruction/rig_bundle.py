"""Joint rig calibration: lens + all camera poses + all anchor-tag poses.

Two-stage bridging (anchor_bridge.py) carries the rod cameras' single-tag
depth noise into the upright-tag world model, which the floor cameras then
cannot fit. This solves everything at once instead, across BOTH session
halves jointly:

  - one shared lens (f, k1, k2 - same camera model, same mode),
  - one shared 6D pose per anchor tag (the tags are never moved in flight),
  - a 6D pose per camera PER HALF (battery swaps can nudge the aim), with a
    soft prior tying each camera's two half-positions together (0.25 m),
    which pins down cameras that see only two tags in one half.

The world frame is fixed by construction: tag 0's centre is the origin and
it lies flat (only its in-plane yaw is free); tag 1's centre is pinned to
the +x axis (distance free, orientation free).

Observations are the per-corner MEDIAN pixel positions over the sampled
frames (cameras and tags are static within a half), from the detection
JSONs written by the flight anchor-detection pass.

Usage:
    python tracks/rig_bundle.py --detections output/flight_anchors \
        --tag-size 0.182 --out rigs/vej02_rig_solution.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

SIZE = (3840, 2160)
MIN_FRAMES = 20          # a (camera, tag) pair needs this many sightings
ROD_CAMS = ("blue_rod", "pink_rod")
CROSS_HALF_SIGMA_M = 0.08
CROSS_HALF_WEIGHT_PX = 3.0   # px-equivalent weight of 1 sigma of position drift


def tag_obj(tag_size_m):
    s2 = tag_size_m / 2
    return np.array([[-s2, -s2, 0], [s2, -s2, 0], [s2, s2, 0], [-s2, s2, 0]], float)


def load_observations(files, min_frames=MIN_FRAMES):
    """{camera: {tag_id: median 4x2 px corners}} for one half."""
    obs = {}
    for path in files:
        data = json.loads(path.read_text())
        per_tag = defaultdict(list)
        for dets in data["frames"].values():
            for tid, det in dets.items():
                per_tag[int(tid)].append(det["corners"])
        obs[data["camera"]] = {tid: np.median(np.float64(cs), axis=0)
                               for tid, cs in per_tag.items() if len(cs) >= min_frames}
    return obs


def initial_values(obs, tag_size_m, f0, k10, k20, tags=None):
    """Rough init for one half: rod cams + frame tags via the two-tag
    construction, then alternately init cameras from >=2 known tags and
    bridge unknown tags through initialized cameras."""
    from anchor_bridge import tag_pose, frame_T_WC
    K = np.array([[f0, 0, SIZE[0] / 2], [0, f0, SIZE[1] / 2], [0, 0, 1.0]])
    D = np.array([k10, k20, 0, 0, 0.0])
    obj = tag_obj(tag_size_m)
    cams = {}
    tags = dict(tags) if tags else {}
    for cam in ROD_CAMS:
        if cam not in obs or not all(i in obs[cam] for i in (0, 1)):
            continue
        twc = frame_T_WC({0: {"corners": obs[cam][0]}, 1: {"corners": obs[cam][1]}},
                         tag_size_m, K, D)
        if twc is None:
            continue
        R_wc, t_wc, _ = twc
        cams[cam] = (R_wc.T, -R_wc.T @ t_wc)          # store world->camera
        for tid, px in obs[cam].items():
            if tid in tags:
                continue
            p = tag_pose(px, tag_size_m, K, D)
            if p is not None:
                R_ct, t_ct, _ = p
                tags[tid] = (R_wc @ R_ct, R_wc @ t_ct + t_wc)
    for _ in range(4):
        grew = False
        for cam, per_tag in obs.items():
            if cam in cams:
                continue
            o, i = [], []
            for tid, px in per_tag.items():
                if tid in tags:
                    R_wt, c_wt = tags[tid]
                    o.append((R_wt @ obj.T).T + c_wt)
                    i.append(px)
            if len(o) < 2:
                continue
            ok, rv, tv = cv2.solvePnP(np.concatenate(o), np.concatenate(i), K, D,
                                      flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                R_cw, _ = cv2.Rodrigues(rv)
                cams[cam] = (R_cw, tv.ravel())
                grew = True
        for cam, (R_cw, t_cw) in cams.items():
            for tid, px in obs[cam].items():
                if tid in tags:
                    continue
                p = tag_pose(px, tag_size_m, K, D)
                if p is None:
                    continue
                R_ct, t_ct, _ = p
                tags[tid] = (R_cw.T @ R_ct, R_cw.T @ (t_ct - t_cw))
                grew = True
        if not grew:
            break
    return cams, tags


def pack(cams, tags, cam_keys, tag_ids, f0, k10, k20):
    x = [f0, k10, k20]
    for key in cam_keys:
        R_cw, t_cw = cams[key]
        x.extend(cv2.Rodrigues(R_cw)[0].ravel())
        x.extend(t_cw)
    for tid in tag_ids:
        R_wt, c_wt = tags[tid]
        if tid == 0:
            x.append(np.arctan2(R_wt[1, 0], R_wt[0, 0]))
        elif tid == 1:
            x.append(max(float(c_wt[0]), 0.1))
            x.extend(cv2.Rodrigues(R_wt)[0].ravel())
        else:
            x.extend(cv2.Rodrigues(R_wt)[0].ravel())
            x.extend(c_wt)
    return np.array(x)


def unpack(x, cam_keys, tag_ids):
    f, k1, k2 = x[0], x[1], x[2]
    i = 3
    cams = {}
    for key in cam_keys:
        cams[key] = (cv2.Rodrigues(x[i:i + 3])[0], x[i + 3:i + 6])
        i += 6
    tags = {}
    for tid in tag_ids:
        if tid == 0:
            cy, sy = np.cos(x[i]), np.sin(x[i])
            tags[0] = (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]]), np.zeros(3))
            i += 1
        elif tid == 1:
            tags[1] = (cv2.Rodrigues(x[i + 1:i + 4])[0], np.array([x[i], 0, 0]))
            i += 4
        else:
            tags[tid] = (cv2.Rodrigues(x[i:i + 3])[0], x[i + 3:i + 6])
            i += 6
    return f, k1, k2, cams, tags


def residuals(x, obs_halves, cam_keys, tag_ids, obj, cross_pairs):
    f, k1, k2, cams, tags = unpack(x, cam_keys, tag_ids)
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1.0]])
    D = np.array([k1, k2, 0, 0, 0.0])
    out = []
    for h, cam in cam_keys:
        R_cw, t_cw = cams[(h, cam)]
        rv, _ = cv2.Rodrigues(R_cw)
        for tid, px in obs_halves[h][cam].items():
            if tid not in tags:
                continue
            R_wt, c_wt = tags[tid]
            world = (R_wt @ obj.T).T + c_wt
            proj, _ = cv2.projectPoints(world, rv, np.float64(t_cw).reshape(3, 1), K, D)
            out.append((proj.reshape(-1, 2) - px).ravel())
    for a, b in cross_pairs:                    # soft tie between half positions
        Ra, ta = cams[a]
        Rb, tb = cams[b]
        pa, pb = -Ra.T @ ta, -Rb.T @ tb
        out.append((pa - pb) * (CROSS_HALF_WEIGHT_PX / CROSS_HALF_SIGMA_M))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", default="output/flight_anchors")
    ap.add_argument("--tag-size", type=float, default=0.182)
    ap.add_argument("--f0", type=float, default=1287.0)
    ap.add_argument("--k10", type=float, default=-0.14)
    ap.add_argument("--k20", type=float, default=0.016)
    ap.add_argument("--out", default="rigs/vej02_rig_solution.json")
    ap.add_argument("--half-names", nargs="*", default=None,
                    help="labels for the detection sets in file order (default half1, half2, ...); "
                         "a per-parabola rig from a second-half parabola needs `--half-names half2`")
    args = ap.parse_args()

    files = sorted(Path(args.detections).glob("*.json"))
    by_cam = defaultdict(list)
    for f in files:
        by_cam[f.stem.split("__")[0]].append(f)
    n_halves = max(len(v) for v in by_cam.values())
    half_names = args.half_names or [f"half{h + 1}" for h in range(n_halves)]
    if len(half_names) != n_halves:
        raise SystemExit(f"--half-names has {len(half_names)} labels for {n_halves} detection sets")

    obs_halves, cams0, tags0, cam_keys = [], {}, {}, []
    for h in range(n_halves):
        obs = load_observations([by_cam[c][h] for c in by_cam if len(by_cam[c]) > h])
        obs_halves.append(obs)
        c0, tags0 = initial_values(obs, args.tag_size, args.f0, args.k10, args.k20,
                                   tags=tags0)
        for cam, pose in c0.items():
            cams0[(h, cam)] = pose
            cam_keys.append((h, cam))
    tag_ids = sorted(tags0)
    for t in (0, 1):
        tags0.setdefault(t, (np.eye(3), np.zeros(3)))
    by_name = defaultdict(list)
    for key in cam_keys:
        by_name[key[1]].append(key)
    cross_pairs = [(v[0], v[1]) for v in by_name.values() if len(v) == 2]

    obj = tag_obj(args.tag_size)
    x0 = pack(cams0, tags0, cam_keys, tag_ids, args.f0, args.k10, args.k20)
    r0 = residuals(x0, obs_halves, cam_keys, tag_ids, obj, cross_pairs)
    sol = least_squares(residuals, x0,
                        args=(obs_halves, cam_keys, tag_ids, obj, cross_pairs),
                        loss="soft_l1", f_scale=3.0, max_nfev=600)
    f, k1, k2, cams, tags = unpack(sol.x, cam_keys, tag_ids)

    per_cam, i = {}, 0
    for h, cam in cam_keys:
        n = sum(8 for tid in obs_halves[h][cam] if tid in tags)
        per_cam[(h, cam)] = float(np.abs(sol.fun[i:i + n]).mean())
        i += n
    rms = float(np.sqrt(np.mean(sol.fun[:i] ** 2)))
    rms0 = float(np.sqrt(np.mean(r0[:i] ** 2)))

    result = {"convention": "p_camera = R @ p_world + t (R, t below are world->camera); "
                            "camera position in world = -R.T @ t",
              "world_frame": f"origin at tag36h11:0 centre, x toward tag36h11:1 centre, "
                             f"z up; tag size {args.tag_size} m",
              "lens": {"f": round(f, 2), "k1": round(k1, 5), "k2": round(k2, 5),
                       "model": "pinhole + radial k1,k2, principal point at centre"},
              "reproj_rms_px": round(rms, 2), "reproj_rms_px_init": round(rms0, 2),
              "tags": {}, "halves": {}}
    for tid in tag_ids:
        R_wt, c_wt = tags[tid]
        result["tags"][str(tid)] = {"R": R_wt.tolist(),
                                    "centre_w": np.round(c_wt, 4).tolist()}
    for h in range(n_halves):
        entry = {}
        for (hh, cam) in cam_keys:
            if hh != h:
                continue
            R_cw, t_cw = cams[(h, cam)]
            entry[cam] = {"R": R_cw.tolist(), "t": list(t_cw),
                          "position_w": (-R_cw.T @ t_cw).round(4).tolist(),
                          "mean_resid_px": round(per_cam[(h, cam)], 2),
                          "tags_used": sorted(t for t in obs_halves[h][cam] if t in tags)}
        result["halves"][half_names[h]] = {"cameras": entry}

    Path(args.out).write_text(json.dumps(result, indent=2))
    print(f"lens f={f:.1f} k1={k1:.4f} k2={k2:.4f}, reproj rms {rms0:.1f} -> {rms:.2f} px")
    print(f"tag0-1 centre distance: {np.linalg.norm(tags[1][1] - tags[0][1]):.4f} m")
    for tid in tag_ids:
        print(f"   tag {tid}: centre {np.round(tags[tid][1], 3).tolist()}")
    for h in range(n_halves):
        print(f"== {half_names[h]}")
        for (hh, cam) in cam_keys:
            if hh != h:
                continue
            e = result["halves"][half_names[h]]["cameras"][cam]
            print(f"   {cam}: at {e['position_w']} m, mean resid {e['mean_resid_px']} px, "
                  f"tags {e['tags_used']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
