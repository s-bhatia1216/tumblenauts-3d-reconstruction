"""Stage F validation of the multi-camera product for one parabola.

1. Tier accuracy vs rod-pair truth: at ticks where the full solve has a
   stereo_rod point, re-solve WITHOUT the rod pair and measure how far each
   lower tier lands from that point (the honest per-tier error).
2. Leave-one-camera-out: for every camera, solve without it, then project
   the solution into that camera and measure the perpendicular distance to
   the camera's own mask ray (metric, m) at ticks where the camera saw the
   robot. A camera whose rays agree with the others' solution is well posed;
   a large value flags that camera's pose (the polka weak spot) or its masks.
3. Coverage table per robot per tier, for the plan's before/after.

Writes output/p<NN>_multicam/validation.json and prints the tables.

Usage:
    python experiments/p01_validate.py --parabola 1 [--obs-root ... --det-root ... --grid-dt ...]
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
import multiview_tracks as mv  # noqa: E402

PY = sys.executable
TIERS = ("stereo_rod", "stereo_mixed", "stereo_polka", "pnp", "single_ray", "interp")


def key(r, dt):
    return (r["robot"], round(float(r["t_ref_s"]) / dt))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, default=1)
    ap.add_argument("--grid-dt", type=float, default=0.1)
    ap.add_argument("--obs-root", default="output/vej02_dense")
    ap.add_argument("--det-root", default="output/vej02_para")
    ap.add_argument("--moving-cam", action="append", default=[])
    ap.add_argument("--rig", default="rigs/vej02_rig_solution.json",
                    help="must be the rig the product was solved with")
    args = ap.parse_args()
    n, dt = args.parabola, args.grid_dt
    base = f"output/p{n:02d}_multicam"
    common = ["--grid-dt", str(dt), "--obs-root", args.obs_root, "--det-root", args.det_root,
              "--rig", args.rig]
    for m in args.moving_cam:
        common += ["--moving-cam", m]
    scratch = f"{base}/validation_runs"

    full = {}
    with open(ROOT / base / "poses3d.csv") as fh:
        for r in csv.DictReader(fh):
            full[key(r, dt)] = r
    truth = {k: np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
             for k, r in full.items() if r["tier"] == "stereo_rod"}
    out = {"parabola": n, "grid_dt": dt, "rig": args.rig, "n_rows": len(full), "n_truth": len(truth)}

    # 1) tiers vs rod truth: solve without the rod pair
    norod = {}
    with open(ROOT / solve_dir(n, scratch, "norod", common + ["--exclude-cams", "blue_rod", "pink_rod"]) / "poses3d.csv") as fh:
        for r in csv.DictReader(fh):
            norod[key(r, dt)] = r
    err = defaultdict(list)
    for k, p in truth.items():
        r = norod.get(k)
        if r is None:
            continue
        q = np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
        err[r["tier"]].append((float(np.linalg.norm(q - p)), float(r["e95_m"])))
    out["tier_error_vs_rod_truth_m"] = {}
    print("== tier error vs rod-pair truth (solve without the rod cameras)")
    for tier in TIERS:
        v = err.get(tier)
        if not v:
            continue
        e = np.array([x[0] for x in v])
        within = float(np.mean([x[0] <= x[1] for x in v]))
        out["tier_error_vs_rod_truth_m"][tier] = {
            "n": int(len(e)), "median": round(float(np.median(e)), 4),
            "p95": round(float(np.percentile(e, 95)), 4), "frac_within_own_e95": round(within, 3)}
        print(f"   {tier:13s} n={len(e):4d}  median {100*np.median(e):5.1f} cm  p95 {100*np.percentile(e, 95):5.1f} cm"
              f"  within own e95: {100*within:4.0f}%")

    # 2) leave-one-camera-out
    K, D, rig = mv.load_rig(ROOT / args.rig)
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)
    half = para["half"]
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())["halves"][half]["offsets_s"]
    mv.load_geometry(ROOT / "rigs/vej02_robot_geometry.json")
    out["leave_one_camera_out_perp_m"] = {}
    print("== leave-one-camera-out: perpendicular distance from the others' solution to this camera's rays")
    cams = list(mv.STATIC_CAMS)
    movers = {}
    for m in args.moving_cam:
        name, path = m.split("=", 1)
        movers[name] = mv.MovingCamera(ROOT / path)
        cams.append(name)
    for cam in cams:
        stem = Path(para["cameras"][cam]["file"]).stem
        obs_path = ROOT / args.obs_root / f"p{n:02d}_{cam}" / stem / "robots.csv"
        if not obs_path.exists():
            continue
        obs = mv.load_rays_csv(obs_path, sync[cam]["offset"], None)
        rows = {}
        with open(ROOT / solve_dir(n, scratch, f"no_{cam}", common + ["--exclude-cams", cam]) / "poses3d.csv") as fh:
            for r in csv.DictReader(fh):
                rows[key(r, dt)] = r
        per_tier = defaultdict(list)
        for (robot, tk), r in rows.items():
            if robot not in obs:
                continue
            hit = mv.nearest(obs[robot], tk * dt)
            if hit is None:
                continue
            pose = (rig[half][cam] if cam in mv.STATIC_CAMS else movers[cam](hit[0]))
            if pose is None:
                continue
            o, d = mv.make_ray(K, D, *pose, hit[1])
            p = np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
            per_tier[r["tier"]].append(mv.perp_dist(o, d, p))
        allv = np.concatenate([np.array(v) for v in per_tier.values()]) if per_tier else np.array([])
        entry = {"n": int(len(allv)),
                 "median": round(float(np.median(allv)), 4) if len(allv) else None,
                 "p95": round(float(np.percentile(allv, 95)), 4) if len(allv) else None,
                 "by_tier": {t: {"n": len(v), "median": round(float(np.median(v)), 4)} for t, v in per_tier.items()}}
        out["leave_one_camera_out_perp_m"][cam] = entry
        if len(allv):
            print(f"   {cam:12s} n={len(allv):4d}  median {100*entry['median']:5.1f} cm  p95 {100*entry['p95']:5.1f} cm   "
                  + "  ".join(f"{t}:{100*np.median(v):.0f}" for t, v in sorted(per_tier.items())))

    # 3) coverage
    rep = json.loads((ROOT / base / "report.json").read_text())
    out["coverage"] = {rob: {"coverage_0g_pct": v["coverage_0g_pct"], "tiers": v["tiers"]}
                       for rob, v in rep["robots"].items()}
    print("== coverage of the 0g window")
    for rob, v in out["coverage"].items():
        print(f"   {rob:15s} {v['coverage_0g_pct']:5.1f}%  " + "  ".join(f"{t}={v['tiers'].get(t, 0)}" for t in TIERS))
    (ROOT / base / "validation.json").write_text(json.dumps(out, indent=1))
    print(f"-> {base}/validation.json")


def solve_dir(n, scratch, name, extra):
    out = f"{scratch}/{name}"
    cmd = [PY, "reconstruction/multiview_tracks.py", "--parabola", str(n), "--out", out, *extra]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(r.stderr[-800:])
    return out


if __name__ == "__main__":
    main()
