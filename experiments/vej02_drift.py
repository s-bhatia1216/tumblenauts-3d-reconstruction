"""Free-drift analysis of the VEJ02 whole-robot flight tracks.

For every (parabola, robot): take the track points inside the 0g core, split
into continuous segments (gap <= 0.35 s), and fit each segment >= 2.5 s with a
per-axis quadratic x(t) = x0 + v0 t + 1/2 a t^2. The quadratic term measures
the residual acceleration the robot felt (aircraft residual g + any thrust or
contact); the fit RMS measures track noise independently of the ray gap.

Prints a per-parabola table and writes motion/vej02_drift.json.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MAX_GAP_S = 0.35
MIN_SEG_S = 2.5

table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
paras = {p["parabola"]: p for p in table["parabolas"]}

report = {}
for n, para in paras.items():
    path = REPO / f"tracks/vej02_tracks/p{n:02d}.csv"
    if not path.exists():
        continue
    by_robot = defaultdict(list)
    for r in csv.DictReader(open(path)):
        t = float(r["t_ref_s"])
        if r.get("tier", "trusted") != "trusted":
            continue  # low-trust polka fill-ins are ~10 cm; not for science
        if para["ref_start_s"] <= t <= para["ref_end_s"]:
            by_robot[r["robot"]].append(
                (t, float(r["x_m"]), float(r["y_m"]), float(r["z_m"])))
    dur = para["ref_end_s"] - para["ref_start_s"]
    rep = {}
    for robot, pts in sorted(by_robot.items()):
        pts.sort()
        t = np.array([p[0] for p in pts])
        p = np.array([p[1:] for p in pts])
        cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S)
        segs = []
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
            if b - a < 3 or t[b - 1] - t[a] < MIN_SEG_S:
                continue
            ts, ps = t[a:b] - t[a], p[a:b]
            A = np.vstack([np.ones_like(ts), ts, 0.5 * ts ** 2]).T
            coef, *_ = np.linalg.lstsq(A, ps, rcond=None)   # (3 params, 3 axes)
            resid = ps - A @ coef
            v0, acc = coef[1], coef[2]
            v_mid = v0 + acc * ts[-1] / 2
            segs.append({
                "t0": round(t[a], 1), "dur_s": round(ts[-1], 1), "n": int(b - a),
                "speed_mps": round(float(np.linalg.norm(v_mid)), 3),
                "accel_mps2": round(float(np.linalg.norm(acc)), 3),
                "accel_xyz": [round(float(x), 3) for x in acc],
                "fit_rms_cm": round(float(np.sqrt((resid ** 2).sum(1).mean())) * 100, 2)})
        if not segs:
            continue
        rep[robot] = {
            "points": len(t),
            "coverage_pct": round(100 * len(t) * 0.1 / dur, 1),
            "segments": segs,
            "median_accel_mps2": round(float(np.median([s["accel_mps2"] for s in segs])), 3),
            "median_speed_mps": round(float(np.median([s["speed_mps"] for s in segs])), 3),
            "median_fit_rms_cm": round(float(np.median([s["fit_rms_cm"] for s in segs])), 2)}
    report[n] = {"dur_s": round(dur, 1), "robots": rep}

out = REPO / "motion/vej02_drift.json"
out.write_text(json.dumps(report, indent=1))

print(f"{'par':>3} {'robot':22s} {'pts':>4} {'cov%':>5} {'segs':>4} "
      f"{'speed':>6} {'|a|':>6} {'rms cm':>6}")
for n, rep in report.items():
    for robot, r in rep["robots"].items():
        print(f"{n:3d} {robot:22s} {r['points']:4d} {r['coverage_pct']:5.1f} "
              f"{len(r['segments']):4d} {r['median_speed_mps']:6.3f} "
              f"{r['median_accel_mps2']:6.3f} {r['median_fit_rms_cm']:6.2f}")
all_segs = [s for rep in report.values() for r in rep["robots"].values()
            for s in r["segments"]]
acc = np.array([s["accel_mps2"] for s in all_segs])
rms = np.array([s["fit_rms_cm"] for s in all_segs])
print(f"\n{len(all_segs)} drift segments | residual accel median "
      f"{np.median(acc):.3f} m/s^2 ({np.median(acc)/9.81*1000:.0f} mg), "
      f"90th {np.percentile(acc, 90):.3f} | fit rms median {np.median(rms):.2f} cm")
print(f"-> {out}")
