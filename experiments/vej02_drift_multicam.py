"""Free-drift analysis on the six-camera products (output/pNN_multicam).

Same fit as experiments/vej02_drift.py (per-axis quadratic over continuous
segments >= 2.5 s inside the 0g window; the quadratic term is the residual
acceleration, the fit RMS the track noise), applied to the RAW stereo fixes of
the 25 Hz products instead of the legacy rod-pair tracks. Two variants:

  rod      stereo_rod rows only (the rod-pair crossing, e95 6.8 cm): the same
           instrument as the legacy tracks, now under the per-parabola rigs
           and at 25 Hz
  stereo   stereo_rod + stereo_mixed rows (e95 up to ~0.3 m): more segments,
           noisier positions

Positions are the raw fixes (raw_x_m..), not the smoothed track: the smoother
assumes constant velocity and would bias the acceleration estimate. The
legacy motion/vej02_drift.json is untouched; this writes
motion/vej02_drift_multicam.json and prints both variants next to the legacy
numbers.

Usage:
    python experiments/vej02_drift_multicam.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MAX_GAP_S = 0.35
MIN_SEG_S = 2.5
DT = 0.04
VARIANTS = {"rod": ("stereo_rod",), "stereo": ("stereo_rod", "stereo_mixed")}
DRIFTERS = {"Barbie (Z6)", "Frozen (Z9)"}


def fit_segments(pts):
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
        coef, *_ = np.linalg.lstsq(A, ps, rcond=None)
        resid = ps - A @ coef
        v0, acc = coef[1], coef[2]
        v_mid = v0 + acc * ts[-1] / 2
        segs.append({"t0": round(float(t[a]), 2), "dur_s": round(float(ts[-1]), 1), "n": int(b - a),
                     "speed_mps": round(float(np.linalg.norm(v_mid)), 3),
                     "accel_mps2": round(float(np.linalg.norm(acc)), 3),
                     "accel_xyz": [round(float(x), 3) for x in acc],
                     "fit_rms_cm": round(float(np.sqrt((resid ** 2).sum(1).mean())) * 100, 2)})
    return segs


def main():
    table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
    paras = {p["parabola"]: p for p in table["parabolas"]}
    legacy = json.loads((REPO / "motion/vej02_drift.json").read_text())
    out = {"method": __doc__.split("\n\n")[1].strip(), "variants": {}}
    for name, tiers in VARIANTS.items():
        report = {}
        for n, para in paras.items():
            path = REPO / f"output/p{n:02d}_multicam/poses3d.csv"
            if not path.exists():
                continue
            by_robot = defaultdict(list)
            for r in csv.DictReader(open(path)):
                t = float(r["t_ref_s"])
                if r["tier"] not in tiers or r["raw_x_m"] == "":
                    continue
                if para["ref_start_s"] <= t <= para["ref_end_s"]:
                    by_robot[r["robot"]].append((t, float(r["raw_x_m"]), float(r["raw_y_m"]), float(r["raw_z_m"])))
            dur = para["ref_end_s"] - para["ref_start_s"]
            rep = {}
            for robot, pts in sorted(by_robot.items()):
                segs = fit_segments(pts)
                if not segs:
                    continue
                rep[robot] = {"points": len(pts), "coverage_pct": round(100 * len(pts) * DT / dur, 1),
                              "segments": segs,
                              "median_accel_mps2": round(float(np.median([s["accel_mps2"] for s in segs])), 3),
                              "median_speed_mps": round(float(np.median([s["speed_mps"] for s in segs])), 3),
                              "median_fit_rms_cm": round(float(np.median([s["fit_rms_cm"] for s in segs])), 2)}
            report[n] = {"dur_s": round(dur, 1), "robots": rep}
        segs = [s for rep in report.values() for r in rep["robots"].values() for s in r["segments"]]
        dsegs = [s for rep in report.values() for rob, r in rep["robots"].items() if rob in DRIFTERS
                 for s in r["segments"]]
        acc = np.array([s["accel_mps2"] for s in segs])
        rms = np.array([s["fit_rms_cm"] for s in segs])
        dacc = np.array([s["accel_mps2"] for s in dsegs]) if dsegs else np.array([np.nan])
        out["variants"][name] = {
            "tiers": list(tiers), "parabolas": report, "n_segments": len(segs),
            "accel_median_mps2": round(float(np.median(acc)), 3), "accel_p90_mps2": round(float(np.percentile(acc, 90)), 3),
            "accel_median_mg": round(float(np.median(acc)) / 9.81 * 1000, 1),
            "fit_rms_median_cm": round(float(np.median(rms)), 2),
            "drifters": {"n_segments": len(dsegs), "accel_median_mps2": round(float(np.nanmedian(dacc)), 3),
                         "accel_max_mps2": round(float(np.nanmax(dacc)), 3)}}
        print(f"== {name} ({'+'.join(tiers)}): {len(segs)} segments | residual accel median "
              f"{np.median(acc):.3f} m/s^2 ({np.median(acc)/9.81*1000:.0f} mg), 90th {np.percentile(acc, 90):.3f} "
              f"| fit rms median {np.median(rms):.2f} cm | drifters {len(dsegs)} segs, median "
              f"{np.nanmedian(dacc):.3f}, max {np.nanmax(dacc):.3f} m/s^2")
    lsegs = [s for rep in legacy.values() for r in rep["robots"].values() for s in r["segments"]]
    lacc = np.array([s["accel_mps2"] for s in lsegs])
    lrms = np.array([s["fit_rms_cm"] for s in lsegs])
    ldr = [s["accel_mps2"] for rep in legacy.values() for rob, r in rep["robots"].items() if rob in DRIFTERS
           for s in r["segments"]]
    out["legacy"] = {"n_segments": len(lsegs), "accel_median_mps2": round(float(np.median(lacc)), 3),
                     "accel_p90_mps2": round(float(np.percentile(lacc, 90)), 3),
                     "fit_rms_median_cm": round(float(np.median(lrms)), 2),
                     "drifters": {"n_segments": len(ldr), "accel_median_mps2": round(float(np.median(ldr)), 3) if ldr else None,
                                  "accel_max_mps2": round(float(np.max(ldr)), 3) if ldr else None}}
    print(f"== legacy (tracks/vej02_tracks trusted): {len(lsegs)} segments | median {np.median(lacc):.3f} m/s^2 "
          f"({np.median(lacc)/9.81*1000:.0f} mg), 90th {np.percentile(lacc, 90):.3f} | fit rms {np.median(lrms):.2f} cm "
          f"| drifters {len(ldr)} segs, median {np.median(ldr) if ldr else float('nan'):.3f}, max {np.max(ldr) if ldr else float('nan'):.3f}")
    path = REPO / "motion/vej02_drift_multicam.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
