"""Collision audit on the six-camera 25 Hz products (output/pNN_multicam).

Same question and the same verdicts as safety/collision_audit.py (legacy
two-tier tracks): for every robot pair and every tick of 0g, was contact
positively EXCLUDED, was the pair in view but not certifiable (CANDIDATE), or
was the moment blind (UNVERIFIABLE after the kinematic gap check)? The
difference is the evidence. Per robot and tick the feasible regions are now

  ball   a stereo-tier row of poses3d.csv (stereo_rod / stereo_mixed /
         stereo_polka): the RAW stereo fix (raw_x_m..) with the row's own
         e95_m, the per-class error calibrated on raw crossings
         (tracks/pair_error_model.json, 94 %). Not the smoothed position: the
         smoother can sit far from a fix it gated while the row keeps the
         tier label (p01 stereo_rod |smoothed - raw| p95 0.70 m).
  tube   every camera whose SAM 2 mask centroid lies within 75 ms of the
         tick, from EITHER segmentation tree (the product's 25 Hz tracks2d
         or the legacy 10 Hz output/vej02_dense, static cameras; the trees
         were segmented separately and each sees stretches the other
         missed): the ray (per-parabola refined rig; the body camera from
         its per-frame pose at the observation time) clipped to the flight
         volume, radius = that camera-and-tree's monocular perpendicular p95.
  tube   every gated tag read (hamming 0, side >= 18 px, margin >= 25): the
         tag-centre ray, radius = the camera's p95 + half the enclosure
         (the tag sits on the robot's surface).

Monocular p95 per camera and tree is MEASURED here, per parabola, the way
experiments/vej02_pair_errors.py measured it for the legacy rig: at every
stereo_rod row (the raw rod-pair crossing, e95 6.8 cm) the perpendicular
distance from that point to the camera's mask ray, plus the rod point's own
e95. A camera-and-tree with fewer than 50 samples in a parabola takes the
half's pooled value; with fewer than 50 there too, the legacy model's number
(tracks/pair_error_model.json) or 0.5 m for the body camera. The value and
its provenance are written per parabola and camera.

pnp, single_ray and interp rows are NOT regions: their e95 is not calibrated
(pnp 36 % within e95 on p01, single_ray 0-31 % on p07/p13) and interp is a
model prediction, not an observation. Those ticks fall back to the tubes, or
to the blind-gap rule (closest unseen approach (d0' + d1' - 2 v_max T)/2).

Robot universe per parabola: the fleet round's roster (rigs/
vej02_flight_layout.json), kept only if the gated tag detector saw the robot
at least 5 times in some camera or the rod pair triangulated it; a mask-only
label with no tag sighting is treated as a mislabeled mask, as in the legacy
audit, and listed.

Writes safety/out_flight_replay/collision_audit_multicam.json (+ .md table)
and logs one line per parabola to logs/collision_audit_multicam.log.

Usage:
    python safety/collision_audit_multicam.py                 # all 16
    python safety/collision_audit_multicam.py --parabolas 1 7
    tail -f logs/collision_audit_multicam.log
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "reconstruction"))
from common import Bounds  # noqa: E402
from collision_audit import clip_ray, pair_bound  # noqa: E402
import multiview_tracks as mv  # noqa: E402

DT = 0.04
MATCH_TOL = 0.075
BALL_TIERS = ("stereo_rod", "stereo_mixed", "stereo_polka")
TAG_MIN_HITS = 5
MIN_SAMPLES = 50            # monocular-error samples needed to trust a measured p95
FALLBACK_P95 = 0.5          # m, a camera with no measured monocular error anywhere
CLOSE_M = 0.20              # m, ball-ball separations below this are listed for review
TREES = (("multicam", "output/pNN_multicam/tracks2d"), ("dense", "output/vej02_dense"))
LOG = ROOT / "logs/collision_audit_multicam.log"
OUT = ROOT / "safety/out_flight_replay/collision_audit_multicam.json"


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


class Series:
    """Time-sorted observations with a fast nearest-within-tolerance lookup."""

    def __init__(self, items):
        items = sorted(items, key=lambda x: x[0])
        self.t = np.array([x[0] for x in items], dtype=float)
        self.v = [x[1] for x in items]

    def nearest(self, t, tol=MATCH_TOL):
        """(t_obs, value) of the observation nearest t within tol, or None."""
        if not len(self.t):
            return None
        i = int(np.searchsorted(self.t, t))
        best = None
        for j in (i - 1, i):
            if 0 <= j < len(self.t):
                d = abs(self.t[j] - t)
                if d <= tol and (best is None or d < best[0]):
                    best = (d, (float(self.t[j]), self.v[j]))
        return best[1] if best else None


def roster(layout, n):
    rnd = layout["parabola_log_partial"].get(str(n), {}).get("derived", {}).get("round")
    if rnd is None:
        return None
    names = {r["id"]: r["name"] for r in
             json.loads((ROOT / "rigs/zerog_fleet.json").read_text())["robots"]}
    ids = layout["fleet_rounds"][f"round_{rnd}"]
    return {f"{names[i.split()[0]]} ({i.split()[0]})" for i in ids["active"] + [ids["drifter"]]}


def window_file(para, root, cam, name):
    stem = Path(para["cameras"][cam]["file"]).stem
    p = ROOT / root / f"p{para['parabola']:02d}_{cam}" / stem / name
    return p if p.exists() else None


def load_poses(n):
    """{robot: {tick: (p, e95, tier)}} for the stereo tiers; every robot named; rod-seen robots."""
    path = ROOT / f"output/p{n:02d}_multicam/poses3d.csv"
    balls = defaultdict(dict)
    names, rod_seen = set(), set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            names.add(r["robot"])
            if r["tier"] == "stereo_rod":
                rod_seen.add(r["robot"])
            if r["tier"] not in BALL_TIERS or r["raw_x_m"] == "":
                continue
            # the RAW stereo fix, not the smoothed position: the class e95 was calibrated on
            # raw crossings, and the smoother can sit up to 1.7 m from a fix it gated while
            # the row keeps the tier label (p01 stereo_rod: |smoothed - raw| p95 0.70 m)
            k = round(float(r["t_ref_s"]) / DT)
            balls[r["robot"]][k] = (np.array([float(r["raw_x_m"]), float(r["raw_y_m"]), float(r["raw_z_m"])]),
                                    float(r["e95_m"]), r["tier"])
    return dict(balls), names, rod_seen


def load_tag_reads(path, offset, tag_to_robot, robots_ok):
    """detections.csv -> {robot: [(t_ref, (cx, cy))]} after the PnP gates; hit counts."""
    out, hits = defaultdict(list), defaultdict(int)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            robot = tag_to_robot.get(f"{r['family']}:{r['tag_id']}")
            if robot is None or (robots_ok is not None and robot not in robots_ok):
                continue
            if int(r["hamming"]) != 0 or float(r["side_px"]) < mv.PNP_MIN_SIDE \
                    or float(r["decision_margin"]) < mv.PNP_MIN_MARGIN:
                continue
            hits[robot] += 1
            out[robot].append((float(r["time_s"]) + offset, (float(r["cx"]), float(r["cy"]))))
    return out, hits


def flight_volume_box(parabolas):
    """Bounding box of every anchor tag (per-parabola rigs) and every stereo point, +0.5 m."""
    pts = []
    for n in parabolas:
        rig = ROOT / f"rigs/p{n:02d}_rig_solution_refined.json"
        if not rig.exists():
            rig = ROOT / f"rigs/p{n:02d}_rig_solution.json"
        for t in json.loads(rig.read_text())["tags"].values():
            pts.append(t["centre_w"])
        balls, _, _ = load_poses(n)
        for by in balls.values():
            for p, _, _ in by.values():
                pts.append(p)
    pts = np.array(pts, dtype=float)
    return pts.min(axis=0) - 0.5, pts.max(axis=0) + 0.5


class Parabola:
    """Everything the audit needs for one parabola: cameras, 2D observations, stereo balls."""

    def __init__(self, para, layout, tag_to_robot, sync):
        self.para = para
        self.n, self.half = para["parabola"], para["half"]
        n = self.n
        rig_path = ROOT / f"rigs/p{n:02d}_rig_solution_refined.json"
        if not rig_path.exists():
            rig_path = ROOT / f"rigs/p{n:02d}_rig_solution.json"
        self.rig = str(rig_path.relative_to(ROOT))
        self.K, self.D, rig_cams = mv.load_rig(rig_path)
        offsets = sync["halves"][self.half]["offsets_s"]
        out_dir = ROOT / f"output/p{n:02d}_multicam"
        self.robots_ok = roster(layout, n)
        self.cams = {}
        for c in mv.STATIC_CAMS:
            if c in rig_cams[self.half]:
                R, t = rig_cams[self.half][c]
                self.cams[c] = (lambda t_ref, R=R, t=t: (R, t))
        body = out_dir / "cams/body_cam/pose.csv"
        if body.exists():
            self.cams["body_cam"] = mv.MovingCamera(body)
        self.balls, named, self.rod_seen = load_poses(n)
        # mask-centroid observations keyed "cam@tree": the product's own 25 Hz tracks2d
        # tree and the legacy 10 Hz vej02_dense tree (static cameras only). Both are
        # gated SAM 2 masks; either one seeing a robot is evidence, and each
        # (camera, tree) gets its own measured ray error.
        self.rays, self.tags, self.hits = {}, {}, defaultdict(int)
        det_root = f"output/p{n:02d}_multicam/det" if (out_dir / "det").exists() else "output/vej02_para"
        for cam in self.cams:
            off = offsets[cam]["offset"]
            cap = mv.MAX_MASK_PX if cam in mv.STATIC_CAMS else mv.MAX_MASK_PX_MOVING
            for tree, root in TREES:
                if tree == "dense" and cam not in mv.STATIC_CAMS:
                    continue
                f = window_file(para, root.replace("NN", f"{n:02d}"), cam, "robots.csv")
                if f is None:
                    continue
                obs = mv.load_rays_csv(f, off, self.robots_ok, cap)
                self.rays[f"{cam}@{tree}"] = {r: Series([(t, px) for t, px, _ in v]) for r, v in obs.items()}
            f = window_file(para, det_root, cam, "detections.csv")
            if f is not None:
                reads, h = load_tag_reads(f, off, tag_to_robot, self.robots_ok)
                self.tags[cam] = {r: Series(v) for r, v in reads.items()}
                for r, k in h.items():
                    self.hits[r] += k
        mask_names = set().union(*[set(v) for v in self.rays.values()]) if self.rays else set()
        universe = set(named) | mask_names
        if self.robots_ok is not None:
            universe &= self.robots_ok
        self.credible = {r for r in universe if self.hits[r] >= TAG_MIN_HITS or r in self.rod_seen}
        self.dropped = sorted(universe - self.credible)
        self.k0, self.k1 = round(para["ref_start_s"] / DT), round(para["ref_end_s"] / DT)

    def ray(self, cam, hit):
        """World ray for an observation (t_obs, px) of camera cam ("cam" or "cam@tree"), or None."""
        t_obs, px = hit
        pose = self.cams[cam.split("@")[0]](t_obs)
        if pose is None:
            return None
        return mv.make_ray(self.K, self.D, *pose, px)

    def measure_mono(self):
        """Per camera: perpendicular distances from stereo_rod points to the camera's mask
        rays at the same tick, inflated by the rod point's e95 (the legacy construction)."""
        err = defaultdict(list)
        for robot, by in self.balls.items():
            for k, (p, e95, tier) in by.items():
                if tier != "stereo_rod":
                    continue
                t = k * DT
                for cam, per in self.rays.items():
                    ser = per.get(robot)
                    if ser is None:
                        continue
                    hit = ser.nearest(t)
                    if hit is None:
                        continue
                    r = self.ray(cam, hit)
                    if r is None:
                        continue
                    o, d = r
                    if float(np.linalg.norm(p - o)) < 0.3:
                        continue
                    err[cam].append(mv.perp_dist(o, d, p) + e95)
        return err

    def regions(self, p95, lo, hi):
        """{robot: {tick: ([(p0, p1, radius), ...], ball or None)}} over the 0g window."""
        half_encl = max(mv.ENCL_D, mv.ENCL_H) / 2
        regs = {r: {} for r in self.credible}
        for robot in self.credible:
            for k in range(self.k0, self.k1 + 1):
                t = k * DT
                lst, ball = [], None
                bl = self.balls.get(robot, {}).get(k)
                if bl is not None:
                    lst.append((bl[0], bl[0], bl[1]))
                    ball = bl
                for src, extra in ((self.rays, 0.0), (self.tags, half_encl)):
                    for key, per in src.items():
                        ser = per.get(robot)
                        if ser is None:
                            continue
                        hit = ser.nearest(t)
                        if hit is None:
                            continue
                        r = self.ray(key, hit)
                        if r is None:
                            continue
                        o, d = r
                        sr = clip_ray(o, d, lo, hi)
                        if sr is None:
                            continue
                        rad = p95[key] if key in p95 else p95[f"{key}@multicam"]
                        lst.append((o + sr[0] * d, o + sr[1] * d, rad + extra))
                if lst:
                    regs[robot][k] = (lst, ball)
        return regs


def audit_pair(ra, rb, regions, k0, k1, b):
    n_ticks = k1 - k0 + 1
    bound = {}       # tick -> (lb, both balls?, seen distance or None, kind)
    close = []
    for k in range(k0, k1 + 1):
        A = regions[ra].get(k)
        B = regions[rb].get(k)
        if not A or not B:
            continue
        lb = pair_bound(A[0], B[0])
        both = A[1] is not None and B[1] is not None
        d = float(np.linalg.norm(A[1][0] - B[1][0])) if both else None
        kind = "ball-ball" if both else ("ball-tube" if (A[1] or B[1]) else "tube-tube")
        bound[k] = (lb, both, d, kind)
        if both and d < CLOSE_M:
            close.append((k, d, A[1], B[1]))
    out = {"co_ticks": sum(1 for v in bound.values() if v[1]),
           "seen_ticks": len(bound), "coverage": round(len(bound) / n_ticks, 3)}
    v_rel = 2 * b.v_max
    if not bound:
        out.update({"min_seen_m": None, "min_seen_t_ref_s": None, "min_bound_m": None,
                    "excluded_s": 0.0, "excluded_by_kind_s": {}, "cleared_gap_s": 0.0,
                    "candidate_s": 0.0, "unverifiable_s": round(n_ticks * DT, 1),
                    "gaps": 1, "uncleared_gaps": 1, "worst_gap": None,
                    "worst_candidate": None, "close_approaches": []})
        return out
    ks = sorted(bound)
    gaps = []
    if ks[0] > k0:
        gaps.append((k0, ks[0], None, bound[ks[0]][0]))
    for a, c in zip(ks, ks[1:]):
        if c - a > 1:
            gaps.append((a, c, bound[a][0], bound[c][0]))
    if ks[-1] < k1:
        gaps.append((ks[-1], k1, bound[ks[-1]][0], None))
    cleared = unver = 0.0
    unver_gaps = 0
    worst = None
    for a, c, d0, d1 in gaps:
        T = (c - a) * DT
        ok = d0 is not None and d1 is not None and (d0 + d1 - v_rel * T) / 2 > b.d_min
        if ok:
            cleared += T
        else:
            unver += T
            unver_gaps += 1
            if worst is None or T > worst[1]:
                worst = (a * DT, T)
    excl = {k: v for k, v in bound.items() if v[0] > b.d_min}
    by_kind = defaultdict(float)
    for v in excl.values():
        by_kind[v[3]] += DT
    cand_ticks = len(bound) - len(excl)
    seen = [(v[2], k) for k, v in bound.items() if v[2] is not None]
    cand_worst = min((v[0], k) for k, v in bound.items())
    min_seen = min(seen) if seen else None
    # close approaches: contiguous runs of ball-ball ticks under CLOSE_M, each summarised once
    runs = []
    for k, d, A, B in close:
        if runs and k - runs[-1]["_k"] <= 5:
            r = runs[-1]
            if d < r["min_m"]:
                r.update(min_m=d, t_ref_s=round(k * DT, 2), tiers=[A[2], B[2]],
                         e95_m=[round(A[1], 3), round(B[1], 3)],
                         bound_m=round(bound[k][0], 3))
            r["_k"] = k
            r["dur_s"] = round(r["dur_s"] + DT, 2)
        else:
            runs.append({"t_ref_s": round(k * DT, 2), "min_m": d, "dur_s": DT, "tiers": [A[2], B[2]],
                         "e95_m": [round(A[1], 3), round(B[1], 3)], "bound_m": round(bound[k][0], 3),
                         "_k": k})
    for r in runs:
        r.pop("_k")
        r["min_m"] = round(r["min_m"], 3)
    out.update({
        "min_seen_m": None if min_seen is None else round(min_seen[0], 3),
        "min_seen_t_ref_s": None if min_seen is None else round(min_seen[1] * DT, 2),
        "min_bound_m": round(min(v[0] for v in bound.values()), 3),
        "excluded_s": round(len(excl) * DT + cleared, 1),
        "excluded_by_kind_s": {k: round(v, 1) for k, v in sorted(by_kind.items())},
        "cleared_gap_s": round(cleared, 1),
        "candidate_s": round(cand_ticks * DT, 1),
        "unverifiable_s": round(unver, 1),
        "gaps": len(gaps), "uncleared_gaps": unver_gaps,
        "worst_gap": None if worst is None else
        {"t_ref_s": round(worst[0], 2), "dur_s": round(worst[1], 1)},
        "worst_candidate": None if cand_ticks == 0 else
        {"t_ref_s": round(cand_worst[1] * DT, 2), "bound_m": round(cand_worst[0], 3)},
        "close_approaches": runs})
    return out


def fmt_row(n, name, r):
    ms = r["min_seen_m"]
    mb = r["min_bound_m"]
    return (f"{n:3d} {name:<22} {100*r['coverage']:5.1f}% "
            f"{(ms if ms is not None else float('nan')):9.3f} {(mb if mb is not None else float('nan')):7.3f} "
            f"{r['excluded_s']:6.1f}s {r['candidate_s']:6.1f}s {r['unverifiable_s']:7.1f}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabolas", nargs="*", type=int)
    ap.add_argument("--out", default=str(OUT.relative_to(ROOT)))
    args = ap.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    pem = json.loads((ROOT / "tracks/pair_error_model.json").read_text())
    layout = json.loads((ROOT / "rigs/vej02_flight_layout.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    tag_to_robot = {t: r for r, tags in json.loads((ROOT / "robots_zerog.json").read_text()).items()
                    for t in tags}
    mv.load_geometry(ROOT / "rigs/vej02_robot_geometry.json")
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())["parabolas"]
    todo = [p for p in table if (ROOT / f"output/p{p['parabola']:02d}_multicam/poses3d.csv").exists()
            and (not args.parabolas or p["parabola"] in args.parabolas)]
    log(f"six-camera collision audit: {len(todo)} parabolas, d_min {b.d_min} m, v_rel {2*b.v_max} m/s")
    lo, hi = flight_volume_box([p["parabola"] for p in todo])
    log(f"flight volume {np.round(lo, 2).tolist()} .. {np.round(hi, 2).tolist()}")

    # pass 1: load every parabola and measure each camera's monocular error on it
    t_start = time.time()
    pars, errs = {}, {}
    for para in todo:
        P = Parabola(para, layout, tag_to_robot, sync)
        pars[P.n] = P
        errs[P.n] = P.measure_mono()
        log(f"p{P.n:02d} loaded: robots {[r.split(' ')[0] for r in sorted(P.credible)]}"
            + (f", dropped {[r.split(' ')[0] for r in P.dropped]}" if P.dropped else "")
            + "  mono samples " + " ".join(f"{c}:{len(v)}" for c, v in sorted(errs[P.n].items())))
    pooled = defaultdict(lambda: defaultdict(list))
    for n, e in errs.items():
        for c, v in e.items():
            pooled[pars[n].half][c].extend(v)
    mono_table = {}
    for n, P in pars.items():
        mono_table[n] = {}
        keys = set(P.rays) | {f"{c}@multicam" for c in P.cams}
        for key in sorted(keys):
            cam = key.split("@")[0]
            v = errs[n].get(key, [])
            if len(v) >= MIN_SAMPLES:
                mono_table[n][key] = {"p95_m": round(float(np.percentile(v, 95)), 3), "n": len(v),
                                      "median_m": round(float(np.median(v)), 3), "source": "this parabola"}
                continue
            pv = pooled[P.half].get(key, [])
            if len(pv) >= MIN_SAMPLES:
                mono_table[n][key] = {"p95_m": round(float(np.percentile(pv, 95)), 3), "n": len(pv),
                                      "median_m": round(float(np.median(pv)), 3), "source": f"pooled {P.half}"}
                continue
            old = pem["mono_ray_perp_error_m"][P.half].get(cam)
            if old:
                mono_table[n][key] = {"p95_m": old["p95_m"], "n": old["n"], "median_m": old["median_m"],
                                      "source": "legacy pair_error_model"}
            else:
                mono_table[n][key] = {"p95_m": FALLBACK_P95, "n": 0, "median_m": None, "source": "fallback"}
    log("monocular p95 per camera (m), pooled by half: " + json.dumps(
        {h: {c: round(float(np.percentile(v, 95)), 3) for c, v in sorted(cs.items()) if len(v) >= MIN_SAMPLES}
         for h, cs in pooled.items()}))

    # pass 2: the audit
    out = {"method": "see module docstring", "grid_dt_s": DT, "d_min_m": b.d_min,
           "v_rel_bound_mps": 2 * b.v_max, "close_approach_list_below_m": CLOSE_M,
           "flight_volume_lo_m": [round(float(x), 3) for x in lo],
           "flight_volume_hi_m": [round(float(x), 3) for x in hi],
           "mono_pooled_by_half": {h: {c: {"p95_m": round(float(np.percentile(v, 95)), 3),
                                           "median_m": round(float(np.median(v)), 3), "n": len(v)}
                                       for c, v in sorted(cs.items())} for h, cs in pooled.items()},
           "parabolas": {}}
    legacy = ROOT / "safety/out_flight_replay/collision_audit.json"
    legacy_par = json.loads(legacy.read_text())["parabolas"] if legacy.exists() else {}
    tot = defaultdict(float)
    kinds = defaultdict(float)
    print(f"{'par':>3} {'pair':<22} {'cover':>6} {'min seen':>9} {'min bd':>7} "
          f"{'EXCL':>7} {'CAND':>7} {'UNVERIF':>8}", flush=True)
    for i, para in enumerate(todo, 1):
        n = para["parabola"]
        P = pars[n]
        t_p = time.time()
        p95 = {c: v["p95_m"] for c, v in mono_table[n].items()}
        regs = P.regions(p95, lo, hi)
        observed = sorted(r for r in P.credible if regs[r])
        nt = P.k1 - P.k0 + 1
        entry = {"window_s": round(para["ref_end_s"] - para["ref_start_s"], 1), "half": P.half, "rig": P.rig,
                 "robots": observed, "mask_only_dropped": P.dropped,
                 "camera_mono_p95": mono_table[n],
                 "robot_coverage": {r: round(len(regs[r]) / nt, 3) for r in observed},
                 "robot_ball_coverage": {r: round(sum(1 for v in regs[r].values() if v[1]) / nt, 3)
                                         for r in observed},
                 "pairs": {}}
        pe = defaultdict(float)
        for ra, rb in combinations(observed, 2):
            r = audit_pair(ra, rb, regs, P.k0, P.k1, b)
            entry["pairs"][f"{ra} | {rb}"] = r
            print(fmt_row(n, ra.split(" ")[0] + "-" + rb.split(" ")[0], r), flush=True)
            for ca in r["close_approaches"]:
                print(f"      close: {100*ca['min_m']:.1f} cm at {ca['t_ref_s']} s for {ca['dur_s']} s "
                      f"({'+'.join(ca['tiers'])}, e95 {ca['e95_m']}, bound {ca['bound_m']})", flush=True)
            for kk in ("excluded_s", "candidate_s", "unverifiable_s"):
                tot[kk] += r[kk]
                pe[kk] += r[kk]
            tot["window_s"] += entry["window_s"]
            pe["window_s"] += entry["window_s"]
            for kk, v in r["excluded_by_kind_s"].items():
                kinds[kk] += v
            kinds["cleared_gap"] += r["cleared_gap_s"]
        if P.dropped:
            print(f"    !! mask-only, no tag sighting, dropped: "
                  f"{', '.join(d.split(' ')[0] for d in P.dropped)}", flush=True)
        entry["totals"] = {k: round(v, 1) for k, v in pe.items()}
        w = max(pe["window_s"], 1e-9)
        entry["totals_pct"] = {k: round(100 * pe[k] / w, 1) for k in ("excluded_s", "candidate_s", "unverifiable_s")}
        lp = legacy_par.get(str(n))
        if lp:
            lw = max(sum(lp["window_s"] for _ in lp["pairs"]), 1e-9)
            entry["legacy_pct"] = {k: round(100 * sum(r[k] for r in lp["pairs"].values()) / lw, 1)
                                   for k in ("excluded_s", "candidate_s", "unverifiable_s")}
            entry["legacy_robots"] = lp["robots"]
        out["parabolas"][n] = entry
        el = time.time() - t_start
        log(f"p{n:02d} audited in {time.time()-t_p:3.0f} s  [{i}/{len(todo)}]  "
            f"excl {entry['totals_pct']['excluded_s']:.0f}% cand {entry['totals_pct']['candidate_s']:.0f}% "
            f"blind {entry['totals_pct']['unverifiable_s']:.0f}%" +
            (f"  (legacy {entry['legacy_pct']['excluded_s']:.0f}/{entry['legacy_pct']['candidate_s']:.0f}/"
             f"{entry['legacy_pct']['unverifiable_s']:.0f})" if lp else "")
            + f"  ETA {el/i*(len(todo)-i)/60:.1f} min")
    # like-for-like: the same pairs the legacy audit scored, new evidence vs old
    same_new, same_old = defaultdict(float), defaultdict(float)
    for n, e in out["parabolas"].items():
        lp = legacy_par.get(str(n))
        if not lp:
            continue
        for name, r in e["pairs"].items():
            lr = lp["pairs"].get(name)
            if lr is None:
                continue
            for kk in ("excluded_s", "candidate_s", "unverifiable_s"):
                same_new[kk] += r[kk]
                same_old[kk] += lr[kk]
            same_new["window_s"] += e["window_s"]
            same_old["window_s"] += lp["window_s"]
    if same_new["window_s"]:
        out["like_for_like"] = {
            "note": "pairs scored by both audits; six-camera evidence vs legacy two-tier tracks",
            "window_s": round(same_new["window_s"], 1),
            "six_camera_pct": {k: round(100 * same_new[k] / same_new["window_s"], 1)
                               for k in ("excluded_s", "candidate_s", "unverifiable_s")},
            "legacy_pct": {k: round(100 * same_old[k] / same_old["window_s"], 1)
                           for k in ("excluded_s", "candidate_s", "unverifiable_s")}}
    w = max(tot["window_s"], 1)
    out["totals"] = {k: round(v, 1) for k, v in tot.items()}
    out["totals_pct"] = {k: round(100 * tot[k] / w, 1) for k in ("excluded_s", "candidate_s", "unverifiable_s")}
    out["excluded_by_kind_s"] = {k: round(v, 1) for k, v in sorted(kinds.items())}
    if legacy.exists():
        lt = json.loads(legacy.read_text())["totals"]
        lw = max(lt["window_s"], 1)
        out["legacy_totals_pct"] = {k: round(100 * lt[k] / lw, 1) for k in ("excluded_s", "candidate_s", "unverifiable_s")}
        out["legacy_window_s"] = lt["window_s"]
    lines = [f"pair-seconds  EXCLUDED (contact ruled out): {tot['excluded_s']:.0f} of {w:.0f} ({100*tot['excluded_s']/w:.0f}%)",
             f"pair-seconds  CANDIDATE (in view, not excluded): {tot['candidate_s']:.0f} of {w:.0f} ({100*tot['candidate_s']/w:.0f}%)",
             f"pair-seconds  UNVERIFIABLE (blind, cannot be cleared): {tot['unverifiable_s']:.0f} of {w:.0f} ({100*tot['unverifiable_s']/w:.0f}%)",
             f"excluded by evidence: {dict(out['excluded_by_kind_s'])}"]
    if "legacy_totals_pct" in out:
        lines.append(f"legacy audit v3 (two-tier tracks, {out['legacy_window_s']} pair-s): {out['legacy_totals_pct']}")
    if "like_for_like" in out:
        lf = out["like_for_like"]
        lines.append(f"like for like on the {lf['window_s']} pair-s both audits scored: "
                     f"six-camera {lf['six_camera_pct']} vs legacy {lf['legacy_pct']}")
    for ln in lines:
        log(ln)
    path = ROOT / args.out
    path.write_text(json.dumps(out, indent=1))
    write_markdown(out, path.with_suffix(".md"))
    log(f"-> {path} and {path.with_suffix('.md')}")


def write_markdown(out, path):
    rows = ["| parabola | window s | robots | excluded % | candidate % | blind % | legacy excl/cand/blind % "
            "| closest stereo pair | at t_ref s | close approaches < 20 cm |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, e in sorted(out["parabolas"].items(), key=lambda kv: int(kv[0])):
        best = None
        n_close = 0
        for name, r in e["pairs"].items():
            n_close += len(r["close_approaches"])
            if r["min_seen_m"] is not None and (best is None or r["min_seen_m"] < best[0]):
                best = (r["min_seen_m"], name, r["min_seen_t_ref_s"])
        lp = e.get("legacy_pct")
        rows.append(f"| p{int(n):02d} | {e['window_s']} | {len(e['robots'])} | {e['totals_pct']['excluded_s']} | "
                    f"{e['totals_pct']['candidate_s']} | {e['totals_pct']['unverifiable_s']} | "
                    + (f"{lp['excluded_s']} / {lp['candidate_s']} / {lp['unverifiable_s']} ({len(e['legacy_robots'])} robots)" if lp else "none")
                    + " | " + (f"{100*best[0]:.1f} cm {best[1].replace(' | ', ' / ')}" if best else "none")
                    + f" | {best[2] if best else ''} | {n_close} |")
    t = out["totals_pct"]
    rows.append(f"| **flight** | {out['totals']['window_s']} pair-s | | **{t['excluded_s']}** | **{t['candidate_s']}** | "
                f"**{t['unverifiable_s']}** | " + (
                    f"{out['legacy_totals_pct']['excluded_s']} / {out['legacy_totals_pct']['candidate_s']} / "
                    f"{out['legacy_totals_pct']['unverifiable_s']} ({out['legacy_window_s']} pair-s)"
                    if "legacy_totals_pct" in out else "") + " | | | |")
    close = ["", "## Close approaches (both robots stereo-tracked, centre separation < 20 cm)", "",
             "| parabola | pair | t_ref s | min cm | dur s | tiers | e95 m | certified bound m |", "|---|---|---|---|---|---|---|---|"]
    for n, e in sorted(out["parabolas"].items(), key=lambda kv: int(kv[0])):
        for name, r in e["pairs"].items():
            for ca in r["close_approaches"]:
                close.append(f"| p{int(n):02d} | {name.replace(' | ', ' / ')} | {ca['t_ref_s']} | {100*ca['min_m']:.1f} | "
                             f"{ca['dur_s']} | {' + '.join(ca['tiers'])} | {ca['e95_m']} | {ca['bound_m']} |")
    cams6 = ("blue_rod", "pink_rod", "blue_polka", "pink_polka", "black_polka", "body_cam")
    mono = ["", "## Monocular perpendicular p95 per camera (m), measured against this product's raw rod-stereo points", "",
            "Each cell: 25 Hz tracks2d tree / legacy vej02_dense tree (n in brackets; 'pooled' = half-pooled, "
            "'legacy' = tracks/pair_error_model.json, 'fb' = 0.5 m fallback).", "",
            "| parabola | " + " | ".join(cams6) + " |", "|---|---|---|---|---|---|---|"]

    def cell(v):
        if v is None:
            return "-"
        src = {"this parabola": "", "legacy pair_error_model": " legacy", "fallback": " fb"}.get(v["source"], " pooled")
        return f"{v['p95_m']} ({v['n']}{src})"
    for n, e in sorted(out["parabolas"].items(), key=lambda kv: int(kv[0])):
        cells = [cell(e["camera_mono_p95"].get(f"{c}@multicam")) + " / " + cell(e["camera_mono_p95"].get(f"{c}@dense"))
                 for c in cams6]
        mono.append(f"| p{int(n):02d} | " + " | ".join(cells) + " |")
    hdr = ["# Six-camera collision audit", "",
           f"Grid {out['grid_dt_s']} s, d_min {out['d_min_m']} m, v_rel bound {out['v_rel_bound_mps']} m/s. "
           f"Excluded pair-seconds by evidence: {out['excluded_by_kind_s']}.", ""]
    if "like_for_like" in out:
        lf = out["like_for_like"]
        hdr += [f"Like for like, on the {lf['window_s']} pair-seconds both audits scored (same pairs): "
                f"six-camera excluded / candidate / blind {lf['six_camera_pct']['excluded_s']} / "
                f"{lf['six_camera_pct']['candidate_s']} / {lf['six_camera_pct']['unverifiable_s']} % "
                f"vs legacy {lf['legacy_pct']['excluded_s']} / {lf['legacy_pct']['candidate_s']} / "
                f"{lf['legacy_pct']['unverifiable_s']} %. The six-camera universe has four robots in every "
                f"parabola (the legacy audit scored only robots the rod pair saw), so the flight totals are "
                f"over more pair-seconds.", ""]
    path.write_text("\n".join(hdr + rows + close + mono) + "\n")


if __name__ == "__main__":
    main()
