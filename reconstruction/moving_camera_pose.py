"""Per-frame world pose of a moving camera (the body cam) from the anchor tags.

The anchor tags' 6D poses are known from the rig solution
(rigs/vej02_rig_solution.json, "tags"), so every frame in which the moving
camera reads >= 2 anchors gives a PnP pose over all their corners (SQPNP,
then refined with LM). A single anchor gives an IPPE pose whose two-fold
ambiguity is resolved against the previous accepted pose (within --hold-s);
with no previous pose a single tag is not used. Frames with no anchors get
no pose - the camera contributes nothing there and nothing is interpolated.

Lens: the shared rig lens by default (same camera model and mode); pass
--calib to use another. Reprojection error per frame is written so Stage F
can judge whether the body cam needs its own lens.

Reads detect_tags.py output (families tag36h11) and writes pose.csv:
    frame, t_cam_s, t_ref_s, n_tags, tags, reproj_px, r1..r9 (R world->camera,
    row-major), t1..t3, cam_x, cam_y, cam_z (camera position in world)

Usage:
    python reconstruction/moving_camera_pose.py \
        output/p01_multicam/anchors/p01_body_cam/<stem>/detections.csv \
        --offset -31.275 --out output/p01_multicam/cams/body_cam/pose.csv
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZE = (3840, 2160)


def tag_obj(size):
    s = size / 2
    return np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], float)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detections")
    ap.add_argument("--rig", default="rigs/vej02_rig_solution.json")
    ap.add_argument("--offset", type=float, required=True,
                    help="seconds to add to camera time to get reference time (sync.json)")
    ap.add_argument("--tag-size", type=float, default=0.182)
    ap.add_argument("--min-margin", type=float, default=25.0)
    ap.add_argument("--max-reproj", type=float, default=8.0,
                    help="px, reject worse frames (static-tag solves)")
    ap.add_argument("--static-tags", type=int, nargs="*", default=[0, 1, 2],
                    help="tags that do not move (mattress); net tags flap in 0g, so when >= 2 "
                         "static tags are read only they are used, and net-only solves get "
                         "--max-reproj-net")
    ap.add_argument("--max-reproj-net", type=float, default=30.0,
                    help="px, gate for solves that include moving (net) tags")
    ap.add_argument("--hold-s", type=float, default=0.5,
                    help="a single-tag pose is accepted only within this long of a good pose")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rig = json.loads((ROOT / args.rig).read_text())
    f = rig["lens"]["f"]
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1.0]])
    D = np.array([rig["lens"]["k1"], rig["lens"]["k2"], 0, 0, 0.0])
    obj = tag_obj(args.tag_size)
    tags_w = {}
    for tid, e in rig["tags"].items():
        R_wt, c_wt = np.array(e["R"]), np.array(e["centre_w"])
        tags_w[int(tid)] = (R_wt @ obj.T).T + c_wt          # 4 corners in world

    by_frame = {}
    with open(args.detections) as fh:
        for r in csv.DictReader(fh):
            if r["family"] != "tag36h11" or int(r["hamming"]) != 0 \
                    or float(r["decision_margin"]) < args.min_margin:
                continue
            tid = int(r["tag_id"])
            if tid not in tags_w:
                continue
            fr = int(r["frame"])
            by_frame.setdefault(fr, {"t": float(r["time_s"]), "tags": {}})
            by_frame[fr]["tags"][tid] = np.float64(json.loads(r["corners"]))

    rows, prev = [], None
    n_multi = n_single = n_rej = 0
    for fr in sorted(by_frame):
        t_cam = by_frame[fr]["t"]
        tags = by_frame[fr]["tags"]
        t_ref = t_cam + args.offset
        static = {i: c for i, c in tags.items() if i in args.static_tags}
        if len(static) >= 2:
            tags, gate, kind_tag = static, args.max_reproj, "static"
        else:
            gate, kind_tag = args.max_reproj_net, "net"
        world = np.concatenate([tags_w[i] for i in sorted(tags)])
        img = np.concatenate([tags[i] for i in sorted(tags)])
        pose = None
        if len(tags) >= 2:
            ok, rv, tv = cv2.solvePnP(world, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                rv, tv = cv2.solvePnPRefineLM(world, img, K, D, rv, tv)
                pose = (rv, tv)
                kind = "multi"
        elif prev is not None and t_ref - prev[0] <= args.hold_s:
            n_sol, rvs, tvs, errs = cv2.solvePnPGeneric(world, img, K, D, flags=cv2.SOLVEPNP_IPPE)
            if n_sol:
                # pick the solution whose camera position is closest to the previous one
                best = None
                for rv, tv in zip(rvs, tvs):
                    R, _ = cv2.Rodrigues(rv)
                    pos = -R.T @ tv.ravel()
                    d = np.linalg.norm(pos - prev[1])
                    if best is None or d < best[0]:
                        best = (d, rv, tv)
                if best[0] < 0.3:
                    pose = (best[1], best[2])
                    kind = "single"
        if pose is None:
            continue
        rv, tv = pose
        proj, _ = cv2.projectPoints(world, rv, tv, K, D)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        if err > gate:
            n_rej += 1
            continue
        R, _ = cv2.Rodrigues(rv)
        t = tv.ravel()
        pos = -R.T @ t
        prev = (t_ref, pos)
        if kind == "multi":
            n_multi += 1
        else:
            n_single += 1
        rows.append([fr, round(t_cam, 4), round(t_ref, 4), len(tags),
                     " ".join(str(i) for i in sorted(tags)) + ("" if kind_tag == "static" else " (net)"),
                     round(err, 2),
                     *np.round(R.ravel(), 6), *np.round(t, 4), *np.round(pos, 4)])

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_cam_s", "t_ref_s", "n_tags", "tags", "reproj_px",
                    *[f"r{i}" for i in range(1, 10)], "t1", "t2", "t3", "cam_x", "cam_y", "cam_z"])
        w.writerows(rows)
    errs = np.array([r[5] for r in rows]) if rows else np.array([np.nan])
    print(f"{len(by_frame)} frames with anchors -> {len(rows)} poses "
          f"({n_multi} multi-tag, {n_single} single-tag, {n_rej} rejected > {args.max_reproj} px); "
          f"reproj median {np.nanmedian(errs):.2f} px, p95 {np.nanpercentile(errs, 95):.2f} px")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
