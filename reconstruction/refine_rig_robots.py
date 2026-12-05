"""Refine the floor (polka) camera poses using the robots as calibration targets.

The flight rig solve (rig_bundle.py) places each polka camera from only 3-4
far, upright anchor tags, which leaves 10-30 cm of ray error. But every
trusted rod-pair point (tracks/vej02_tracks, tier == trusted) is a known
world point, and the polka camera's SAM 2 mask centroid of the same robot
at the same instant is its image: hundreds of 3D-2D correspondences per
half, spread through the arena volume, exactly where the robots fly.

Per (half, polka camera) this re-solves the 6-DoF pose (lens fixed) by
minimising anchor-corner reprojection (sigma 2 px) plus robot-centroid
reprojection (sigma 10 px) with a soft-L1 loss, and VALIDATES it two-fold:
fit on even-numbered parabolas, test on odd, and vice versa, reporting the
perpendicular distance from the trusted point to the camera's ray on the
held-out parabolas before and after. The final pose uses all parabolas.

Writes a NEW rig file (default rigs/vej02_rig_solution_refined.json, same
schema, with provenance); the shipped rig is never modified. Use it with
multiview_tracks.py --rig.

Usage:
    python reconstruction/refine_rig_robots.py
    python reconstruction/refine_rig_robots.py --cams black_polka --halves half1
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
import multiview_tracks as mv  # noqa: E402
from rig_bundle import load_observations, tag_obj  # noqa: E402

POLKA = ("blue_polka", "pink_polka", "black_polka")
SIG_ANCHOR_PX = 2.0
SIG_ROBOT_PX = 10.0
MIN_ROBOT_PTS = 25


def project(K, D, R, t, X):
    rv, _ = cv2.Rodrigues(R)
    p, _ = cv2.projectPoints(np.float64(X).reshape(-1, 3), rv, np.float64(t).reshape(3, 1), K, D)
    return p.reshape(-1, 2)


def lens(K, D, x=None):
    """(K, D) with f, k1, k2 replaced by x when a per-camera lens is fitted."""
    if x is None:
        return K, D
    K2 = K.copy()
    K2[0, 0] = K2[1, 1] = x[0]
    return K2, np.array([x[1], x[2], 0, 0, 0.0])


def fit(K, D, R0, t0, anchor_world, anchor_px, rob_world, rob_px, fit_lens=False):
    x0 = np.concatenate([cv2.Rodrigues(R0)[0].ravel(), t0])
    if fit_lens:
        x0 = np.concatenate([x0, [K[0, 0], D[0], D[1]]])

    def resid(x):
        R, _ = cv2.Rodrigues(x[:3])
        Kx, Dx = lens(K, D, x[6:9] if fit_lens else None)
        out = []
        if len(anchor_world):
            out.append(((project(Kx, Dx, R, x[3:6], anchor_world) - anchor_px) / SIG_ANCHOR_PX).ravel())
        if len(rob_world):
            out.append(((project(Kx, Dx, R, x[3:6], rob_world) - rob_px) / SIG_ROBOT_PX).ravel())
        return np.concatenate(out)
    sol = least_squares(resid, x0, loss="soft_l1", f_scale=1.0, max_nfev=600)
    R, _ = cv2.Rodrigues(sol.x[:3])
    Kx, Dx = lens(K, D, sol.x[6:9] if fit_lens else None)
    return R, sol.x[3:6], (Kx, Dx), sol


def perp_errors(K, D, R, t, rob_world, rob_px):
    o = -R.T @ t
    out = []
    for X, px in zip(rob_world, rob_px):
        _, d = mv.make_ray(K, D, R, t, px)
        out.append(mv.perp_dist(o, d, X))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", default="rigs/vej02_rig_solution.json")
    ap.add_argument("--anchors", default="output/flight_anchors")
    ap.add_argument("--tracks", default="tracks/vej02_tracks",
                    help="directory of p<NN>.csv with a trusted tier (legacy tracks)")
    ap.add_argument("--poses3d", help="use this multicam poses3d.csv (tier stereo_rod) as the "
                                      "3D targets instead of --tracks; restricts to its parabola")
    ap.add_argument("--obs-root", default="output/vej02_dense")
    ap.add_argument("--cams", nargs="*", default=list(POLKA))
    ap.add_argument("--halves", nargs="*", default=["half1", "half2"])
    ap.add_argument("--fit-lens", action="store_true",
                    help="also fit f, k1, k2 per polka camera (written as a per-camera 'lens')")
    ap.add_argument("--out", default="rigs/vej02_rig_solution_refined.json")
    args = ap.parse_args()

    rig = json.loads((ROOT / args.rig).read_text())
    K, D, rig_cams = mv.load_rig(ROOT / args.rig)
    mv.load_geometry(ROOT / "rigs/vej02_robot_geometry.json")
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())["halves"]
    obj = tag_obj(0.182)
    tag_world = {int(tid): (np.array(e["R"]) @ obj.T).T + np.array(e["centre_w"])
                 for tid, e in rig["tags"].items()}

    refined = json.loads(json.dumps(rig))
    refined["provenance"] = ("polka poses refined by refine_rig_robots.py on trusted rod-pair "
                             "points as 3D targets (anchors sigma 2 px, robots sigma 10 px, soft-L1); "
                             "rod cameras, lens and tags unchanged; validation in 'refinement'")
    refined["refinement"] = {}

    poses_rows = None
    if args.poses3d:
        with open(ROOT / args.poses3d) as fh:
            poses_rows = [r for r in csv.DictReader(fh) if r["tier"] == "stereo_rod"]
        only = {int(r["parabola"]) for r in poses_rows}
        table["parabolas"] = [p for p in table["parabolas"] if p["parabola"] in only]
        args.halves = sorted({p["half"] for p in table["parabolas"]})

    for half in args.halves:
        paras = [p for p in table["parabolas"] if p["half"] == half]
        # anchor observations for this half (one file per camera per half)
        files = []
        for cam in args.cams:
            stem = Path(paras[0]["cameras"][cam]["file"]).stem
            f = ROOT / args.anchors / f"{cam}__{stem}.json"
            if f.exists():
                files.append(f)
        anchors = load_observations(files)
        for cam in args.cams:
            if cam not in rig_cams[half]:
                continue
            R0, t0 = rig_cams[half][cam]
            a_world, a_px = [], []
            for tid, px in anchors.get(cam, {}).items():
                if tid in tag_world:
                    a_world.append(tag_world[tid])
                    a_px.append(px)
            a_world = np.concatenate(a_world) if a_world else np.zeros((0, 3))
            a_px = np.concatenate(a_px) if a_px else np.zeros((0, 2))
            # robot correspondences per parabola
            per_para = {}
            for para in paras:
                n = para["parabola"]
                tr = ROOT / args.tracks / f"p{n:02d}.csv"
                stem = Path(para["cameras"][cam]["file"]).stem
                ob = ROOT / args.obs_root / f"p{n:02d}_{cam}" / stem / "robots.csv"
                if not ob.exists() or (poses_rows is None and not tr.exists()):
                    continue
                obs = mv.load_rays_csv(ob, sync[half]["offsets_s"][cam]["offset"], None)
                if poses_rows is not None:
                    targets = [r for r in poses_rows if int(r["parabola"]) == n]
                else:
                    with open(tr) as fh:
                        targets = [r for r in csv.DictReader(fh) if r["tier"] == "trusted"]
                W, P = [], []
                for r in targets:
                    if r["robot"] not in obs:
                        continue
                    hit = mv.nearest(obs[r["robot"]], float(r["t_ref_s"]))
                    if hit is None:
                        continue
                    W.append([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
                    P.append(hit[1])
                if W:
                    per_para[n] = (np.array(W), np.array(P))
            n_pts = sum(len(v[0]) for v in per_para.values())
            if n_pts < MIN_ROBOT_PTS:
                print(f"{half} {cam}: only {n_pts} robot correspondences, skipped")
                continue
            # two-fold validation on held-out parabolas; for a single parabola,
            # on the first vs second half of its window (adjacent ticks are too
            # correlated to be a fair hold-out)
            if len(per_para) >= 2:
                folds = {"even": [n for n in per_para if n % 2 == 0], "odd": [n for n in per_para if n % 2 == 1]}
                sets = {name: ([per_para[n] for n in per_para if n not in ids], [per_para[n] for n in ids])
                        for name, ids in folds.items()}
            else:
                W1, P1 = next(iter(per_para.values()))
                h = len(W1) // 2
                sets = {"first": ([(W1[h:], P1[h:])], [(W1[:h], P1[:h])]),
                        "second": ([(W1[:h], P1[:h])], [(W1[h:], P1[h:])])}
            before, after = [], []
            for test_name, (train, test) in sets.items():
                if not train or not test or not all(len(w) for w, _ in train + test):
                    continue
                Wt = np.concatenate([w for w, _ in train])
                Pt = np.concatenate([p for _, p in train])
                R1, t1, (K1, D1), _ = fit(K, D, R0, t0, a_world, a_px, Wt, Pt, args.fit_lens)
                Wv = np.concatenate([w for w, _ in test])
                Pv = np.concatenate([p for _, p in test])
                before.append(perp_errors(K, D, R0, t0, Wv, Pv))
                after.append(perp_errors(K1, D1, R1, t1, Wv, Pv))
            before = np.concatenate(before) if before else np.array([])
            after = np.concatenate(after) if after else np.array([])
            # final fit on everything
            Wa = np.concatenate([v[0] for v in per_para.values()])
            Pa = np.concatenate([v[1] for v in per_para.values()])
            R2, t2, (K2, D2), sol = fit(K, D, R0, t0, a_world, a_px, Wa, Pa, args.fit_lens)
            pos0, pos2 = -R0.T @ t0, -R2.T @ t2
            rot_deg = float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R2) - 1) / 2, -1, 1))))
            a_res = float(np.abs(project(K2, D2, R2, t2, a_world) - a_px).mean()) if len(a_world) else float("nan")
            entry = {"n_robot_points": int(n_pts), "parabolas": sorted(per_para),
                     "n_anchor_tags": int(len(a_world) // 4),
                     "heldout_perp_before_m": {"median": round(float(np.median(before)), 4),
                                               "p95": round(float(np.percentile(before, 95)), 4)} if len(before) else None,
                     "heldout_perp_after_m": {"median": round(float(np.median(after)), 4),
                                              "p95": round(float(np.percentile(after, 95)), 4)} if len(after) else None,
                     "position_shift_m": round(float(np.linalg.norm(pos2 - pos0)), 4),
                     "rotation_change_deg": round(rot_deg, 3),
                     "anchor_mean_resid_px_after": round(a_res, 2)}
            refined["refinement"][f"{half}/{cam}"] = entry
            e = refined["halves"][half]["cameras"][cam]
            e.update({"R": R2.tolist(), "t": [float(v) for v in t2],
                      "position_w": np.round(pos2, 4).tolist(), "mean_resid_px": round(a_res, 2),
                      "refined_on_robots": True})
            lens_txt = ""
            if args.fit_lens:
                e["lens"] = {"f": round(float(K2[0, 0]), 2), "k1": round(float(D2[0]), 5),
                             "k2": round(float(D2[1]), 5), "model": "pinhole + radial k1,k2, per camera"}
                entry["lens"] = e["lens"]
                lens_txt = f"; lens f {K2[0,0]:.0f} k1 {D2[0]:.3f} k2 {D2[1]:.3f}"
            print(f"{half} {cam}: {n_pts} robot pts over p{sorted(per_para)}; held-out perp error "
                  f"{100*np.median(before):.1f} -> {100*np.median(after):.1f} cm median, "
                  f"p95 {100*np.percentile(before, 95):.1f} -> {100*np.percentile(after, 95):.1f} cm; "
                  f"camera moved {100*np.linalg.norm(pos2 - pos0):.1f} cm, {rot_deg:.2f} deg; "
                  f"anchor resid {a_res:.1f} px{lens_txt}")
    (ROOT / args.out).write_text(json.dumps(refined, indent=2))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
