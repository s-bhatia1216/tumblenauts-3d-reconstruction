"""Aerodynamic drag bound from the VEJ02 free-drift segments.

Linear drag model a = -k v: for each free-drift segment (same segmentation as
vej02_drift.py) take the fitted acceleration component along the mid-segment
velocity direction, a_par = a . v_hat, and regress a_par = -k |v| across all
segments, weighted by 1 / fit_rms^2. Aircraft residual-g is isotropic and
uncorrelated with each robot's velocity direction, so it averages out of the
regression rather than biasing k.

Only the drifter robots (Barbie, Frozen) never thrust, so the drag regression
uses them alone; the active robots' along-track acceleration is reported
separately as a thrust signature (they fire during the parabolas, which shows
up as a_par > 0 and would masquerade as negative drag).

With speeds of 0.03-0.25 m/s and a ~0.1 m/s^2 noise floor per segment, the
expected outcome is k consistent with zero; the 95% upper bound on k (and the
matching lower bound on the decay time 1/k) is the deliverable for the sim.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MAX_GAP_S = 0.35
MIN_SEG_S = 2.5
DRIFTERS = ("Barbie (Z6)", "Frozen (Z9)")

table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())

rows = []  # (speed, a_par, fit_rms_m, parabola, robot)
for para in table["parabolas"]:
    n = para["parabola"]
    path = REPO / f"tracks/vej02_tracks/p{n:02d}.csv"
    if not path.exists():
        continue
    by_robot = defaultdict(list)
    for r in csv.DictReader(open(path)):
        t = float(r["t_ref_s"])
        if r.get("tier", "trusted") != "trusted":
            continue
        if para["ref_start_s"] <= t <= para["ref_end_s"]:
            by_robot[r["robot"]].append((t, float(r["x_m"]), float(r["y_m"]), float(r["z_m"])))
    for robot, pts in sorted(by_robot.items()):
        pts.sort()
        t = np.array([p[0] for p in pts])
        p = np.array([p[1:] for p in pts])
        cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S)
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
            if b - a < 3 or t[b - 1] - t[a] < MIN_SEG_S:
                continue
            ts, ps = t[a:b] - t[a], p[a:b]
            A = np.vstack([np.ones_like(ts), ts, 0.5 * ts ** 2]).T
            coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
            resid = ps - A @ coef
            v_mid = coef[1] + coef[2] * ts[-1] / 2
            speed = float(np.linalg.norm(v_mid))
            if speed < 0.02:  # direction undefined at the noise floor
                continue
            a_par = float(coef[2] @ (v_mid / speed))
            rms = float(np.sqrt((resid ** 2).sum(1).mean()))
            rows.append((speed, a_par, rms, n, robot))

def regress(rows):
    """Weighted through-origin fit a_par = -k v. Returns k, its std error."""
    v = np.array([r[0] for r in rows])
    ap = np.array([r[1] for r in rows])
    wgt = 1.0 / np.array([r[2] for r in rows]) ** 2
    k = -float(np.sum(wgt * v * ap) / np.sum(wgt * v * v))
    se = float(np.sqrt(1.0 / np.sum(wgt * v * v)
                       * np.sum(wgt * (ap + k * v) ** 2) / max(len(v) - 1, 1)))
    return k, se


drift_rows = [r for r in rows if r[4] in DRIFTERS]
active_rows = [r for r in rows if r[4] not in DRIFTERS]

k, se = regress(drift_rows)
k95 = k + 1.645 * se
ap_act = np.array([r[1] for r in active_rows])

print(f"{len(rows)} segments ({len(drift_rows)} drifter, {len(active_rows)} active), "
      f"speeds {min(r[0] for r in rows):.3f}-{max(r[0] for r in rows):.3f} m/s")
print(f"drifters: linear drag k = {k:+.3f} +/- {se:.3f} 1/s  "
      f"({'consistent with zero' if abs(k) < 1.645 * se else 'NONZERO at 90%'})")
if k95 > 0:
    print(f"          95% upper bound k < {k95:.3f} 1/s  ->  "
          f"velocity decay time > {1 / k95:.1f} s")
print(f"actives:  k = {regress(active_rows)[0]:+.3f} 1/s (thrust contaminated, "
      f"a_par median {np.median(ap_act):+.3f} m/s^2 -> along-track burn signature)")

out = REPO / "motion/vej02_drag.json"
out.write_text(json.dumps({
    "drifters": DRIFTERS, "segments_drifter": len(drift_rows),
    "segments_active": len(active_rows),
    "k_per_s": round(k, 4), "k_se": round(se, 4), "k95_per_s": round(k95, 4),
    "decay_time_lower_bound_s": round(1 / k95, 1) if k95 > 0 else None,
    "active_a_par_median_mps2": round(float(np.median(ap_act)), 4),
    "rows": [{"speed": round(s, 3), "a_par": round(a, 4), "rms_cm": round(100 * r, 2),
              "parabola": n, "robot": rob, "drifter": rob in DRIFTERS}
             for s, a, r, n, rob in rows]}, indent=1))
print(f"-> {out}")
