"""Measure point error per camera-pair class, against rod-pair truth.

The audit's error accounting lumped every non-trusted point under one 45 cm
p95, which collapses many observed lower bounds to zero. But the error of a
low-trust point depends on WHICH cameras crossed: rod x blue_polka is a
different instrument from rod x pink_polka(half2). This measures each class
directly, the same way triangulate_robots.py's 7-10 cm numbers were made:

  at every grid instant where the rod pair yields a trusted point (the truth),
  cross every other accepted camera pair for the same robot and record
  |pair point - trusted point|; pool over all parabolas of a half.

Pair acceptance uses exactly triangulate_robots.py's gates (ray gap <= 5 cm,
ray parameters in [0.3, 8]), so the measured population is the population the
tracks actually contain. The trusted class's own point error cannot be
measured this way (it would be zero against itself); it is set from the
error model's trusted pair-distance p95 / 2 and labelled as such.

Writes tracks/pair_error_model.json, consumed by triangulate_robots.py
(per-point e95_m column) and safety/collision_audit.py.

Usage:
    python experiments/vej02_pair_errors.py
"""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
from triangulate_robots import (CAMS, ROD, cross_rays, load_obs, load_rig,  # noqa: E402
                                make_ray, nearest, solve_point)

MAX_GAP = 0.05
GRID_DT = 0.1


def key(a, b):
    return "|".join(sorted((a, b)))


def main():
    K, D, rig_cams = load_rig(ROOT / "rigs/vej02_rig_solution.json")
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    em = json.loads((ROOT / "tracks/error_model.json").read_text())

    errs = {"half1": defaultdict(list), "half2": defaultdict(list)}
    # calibration of the per-point estimator triangulate will write: for the
    # low-trust JOINT solve, is |joint - trusted| <= min(class p95 of its
    # accepted pairs)? Collected only after the class p95s exist (pass 2).
    joint = {"half1": [], "half2": []}  # (used pair keys, joint error)
    # per-camera MONOCULAR ray error: PERPENDICULAR distance (m) from the
    # trusted point to the camera's mask ray, inflated by the trusted point's
    # own position error. Metric, not angular: the pose part of a camera's
    # error does not scale with depth, so meters pool across depths where
    # degrees do not. Consumed by the audit's single-camera clearance test.
    trusted_e95_pre = em["pair_distance_error_m"]["trusted"]["p95"] / 2
    mono = {"half1": defaultdict(list), "half2": defaultdict(list)}
    for para in table["parabolas"]:
        half = para["half"]
        offsets = sync["halves"][half]["offsets_s"]
        obs = {}
        for cam in CAMS:
            o = load_obs(para, cam, offsets[cam]["offset"], "output/vej02_dense")
            if o is not None:
                obs[cam] = o
        if not all(c in obs for c in ROD):
            continue
        robots = sorted(set(obs[ROD[0]]) & set(obs[ROD[1]]))
        t0, t1 = para["ref_start_s"] - 5, para["ref_end_s"] + 5
        for robot in robots:
            for t in np.arange(t0, t1, GRID_DT):
                rays = {}
                for cam in obs:
                    if robot in obs[cam]:
                        px = nearest(obs[cam][robot], t)
                        if px is not None:
                            rays[cam] = make_ray(K, D, *rig_cams[half][cam], px)
                if not all(c in rays for c in ROD):
                    continue
                w, gap, st = cross_rays(*rays[ROD[0]], *rays[ROD[1]])
                if gap > MAX_GAP or not (0.3 < st[0] < 8 and 0.3 < st[1] < 8):
                    continue
                for cam, (o, d) in rays.items():
                    v = w - o
                    if float(np.linalg.norm(v)) < 0.3:
                        continue
                    perp = float(np.linalg.norm(v - (v @ d) * d))
                    # worst-case contribution of the trusted point's own error
                    mono[half][cam].append(perp + trusted_e95_pre)
                inlier_pairs, inlier_cams = [], set()
                for ca, cb in combinations(sorted(rays), 2):
                    if {ca, cb} == set(ROD):
                        continue
                    q, g2, s2 = cross_rays(*rays[ca], *rays[cb])
                    if g2 <= MAX_GAP and 0.3 < s2[0] < 8 and 0.3 < s2[1] < 8:
                        errs[half][key(ca, cb)].append(float(np.linalg.norm(q - w)))
                        if ca not in ROD or cb not in ROD:  # the low-trust population
                            inlier_pairs.append(key(ca, cb))
                            inlier_cams |= {ca, cb}
                if inlier_pairs:  # replicate the low-trust joint solve exactly
                    p = solve_point([rays[c] for c in sorted(inlier_cams)])
                    joint[half].append((inlier_pairs, float(np.linalg.norm(p - w))))

    trusted_e95 = round(em["pair_distance_error_m"]["trusted"]["p95"] / 2, 4)
    out = {"method": "point error vs rod-pair trusted crossing at shared grid instants; "
                     "acceptance gates identical to triangulate_robots.py",
           "trusted_point_e95_m": trusted_e95,
           "trusted_note": "rod-pair class, from error_model trusted pair-distance p95 / 2",
           "halves": {}}
    for half in ("half1", "half2"):
        out["halves"][half] = {}
        print(f"== {half}")
        for k in sorted(errs[half]):
            v = np.array(errs[half][k])
            e = {"n": int(len(v)), "median_m": round(float(np.median(v)), 4),
                 "p95_m": round(float(np.percentile(v, 95)), 4)}
            out["halves"][half][k] = e
            print(f"   {k:28s} n={e['n']:5d}  median {100*e['median_m']:5.1f} cm  "
                  f"p95 {100*e['p95_m']:5.1f} cm")
    # monocular perpendicular ray error per camera (single-camera clearance)
    out["mono_ray_perp_error_m"] = {}
    for half in ("half1", "half2"):
        out["mono_ray_perp_error_m"][half] = {}
        print(f"== {half} monocular ray perpendicular error (vs trusted point, inflated)")
        for cam in sorted(mono[half]):
            v = np.array(mono[half][cam])
            e = {"n": int(len(v)), "median_m": round(float(np.median(v)), 4),
                 "p95_m": round(float(np.percentile(v, 95)), 4)}
            out["mono_ray_perp_error_m"][half][cam] = e
            print(f"   {cam:14s} n={e['n']:5d}  median {100*e['median_m']:5.1f} cm  "
                  f"p95 {100*e['p95_m']:5.1f} cm")
    # calibration: per-point estimator = min class p95 over the point's pairs
    out["joint_calibration"] = {}
    for half in ("half1", "half2"):
        ok = tot = 0
        ratios = []
        for pairs, e in joint[half]:
            est = min(out["halves"][half][k]["p95_m"] for k in pairs)
            tot += 1
            ok += e <= est
            ratios.append(e / est if est > 0 else np.inf)
        if tot:
            out["joint_calibration"][half] = {
                "n": tot, "frac_within_estimate": round(ok / tot, 3),
                "note": "fraction of joint low-trust solves whose true error vs the "
                        "trusted point is <= min(class p95 of their accepted pairs)"}
            print(f"{half} joint calibration: {ok}/{tot} = {100*ok/tot:.1f}% within the "
                  f"min-class-p95 estimate")
    path = ROOT / "tracks/pair_error_model.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
