"""Did we see every possible collision? Audit the flight's pair coverage.

replay_flight.py scores a robot pair only at ticks where BOTH robots hold a
simultaneous triangulated fix. But vision knows more than stereo: a single
camera seeing both robots bounds their separation too — each robot lies on
that camera's ray (clipped to the flight volume) within the camera's measured
perpendicular error, and the minimum distance between the two tubes is a
certified lower bound on separation. One camera CAN prove two robots apart;
it cannot prove them in contact (depth is unknown), so unexcluded sighted
moments are reported as candidate contacts, never discarded.

Per parabola, per robot pair, every 10 Hz tick in [ref_start_s, ref_end_s]
is classified from each robot's feasible region at that tick — a ball
(triangulated fix, radius = its e95_m) or one tube per camera that saw it
(ray segment clipped to the flight volume, radius = that camera's measured
p95 perpendicular error, tracks/pair_error_model.json). The pair's bound is
the best lower bound over region combinations:

  EXCLUDED      bound > d_min: contact positively ruled out at this tick.
  CANDIDATE     both robots in view (stereo or mono) but bound <= d_min:
                a possible contact, caught on camera and reviewable.
  blind gaps    intervals with no bound at all. For a gap of length T
                bracketed by bounds d0', d1', the closest unseen approach is
                (d0' + d1' - 2*v_max*T) / 2; above d_min the gap is CLEARED,
                otherwise UNVERIFIABLE. A gap touching the window edge has a
                free end and is never cleared.
  unseen        robots the rod-camera tag detector credibly saw but that no
                camera's mask tracking produced observations for.

The flight volume is the bounding box of every anchor tag and every
reconstructed track point, expanded 0.5 m (robots cannot leave the netted
cabin). All bounds are 95%-confidence, the same convention as e95 elsewhere.

Writes safety/out_flight_replay/collision_audit.json and prints the table.

Usage:
    python safety/collision_audit.py
"""
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "reconstruction"))
from common import Bounds  # noqa: E402
from triangulate_robots import (CAMS, load_obs, load_rig, make_ray,  # noqa: E402
                                nearest)

TRACKS = ROOT / "tracks/vej02_tracks"
DT = 0.1
S_MIN, S_MAX = 0.2, 12.0   # sanity caps on ray depth; the box does the work


def load_tracks(n, b):
    path = TRACKS / f"p{n:02d}.csv"
    if not path.exists():
        return {}
    by = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        tier = r.get("tier", "trusted")
        e95 = float(r["e95_m"]) if r.get("e95_m") else b.e_pair[tier] / 2
        by[r["robot"]][round(float(r["t_ref_s"]) * 10)] = (
            np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]),
            tier, e95)
    return dict(by)


def robots_with_detections(n, min_hits=5):
    """Robots the rod-camera tag detector credibly saw in this parabola.

    Same gates as the attitude pass (hamming 0, side >= 18 px, decision
    margin >= 25 — tag16h5 false-positives pass looser cuts), and at least
    min_hits detections, so one stray quad cannot put a robot in the net."""
    hits = defaultdict(int)
    for cam in ("blue_rod", "pink_rod"):
        base = ROOT / f"output/vej02_para/p{n:02d}_{cam}"
        if not base.exists():
            continue
        det = next((d / "detections.csv" for d in sorted(base.iterdir())
                    if (d / "detections.csv").exists()), None)
        if det is None:
            continue
        with open(det) as fh:
            for r in csv.DictReader(fh):
                if (int(r["hamming"]) == 0 and float(r["side_px"]) >= 18
                        and float(r["decision_margin"]) >= 25):
                    hits[r["name"]] += 1
    return {name for name, k in hits.items() if k >= min_hits}


def flight_volume_box():
    """Bounding box of every anchor tag and every track point, +0.5 m."""
    pts = []
    rig = json.loads((ROOT / "rigs/vej02_rig_solution.json").read_text())
    for t in rig["tags"].values():
        pts.append(t["centre_w"])
    for path in sorted(TRACKS.glob("p*.csv")):
        for r in csv.DictReader(open(path)):
            pts.append([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
    pts = np.array(pts, dtype=float)
    return pts.min(axis=0) - 0.5, pts.max(axis=0) + 0.5


def clip_ray(o, d, lo, hi):
    """[s0, s1] where o + s*d stays inside the box, within [S_MIN, S_MAX]."""
    t0, t1 = S_MIN, S_MAX
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if not (lo[i] <= o[i] <= hi[i]):
                return None
        else:
            a, c = (lo[i] - o[i]) / d[i], (hi[i] - o[i]) / d[i]
            if a > c:
                a, c = c, a
            t0, t1 = max(t0, a), min(t1, c)
    return (t0, t1) if t1 > t0 else None


def seg_seg_dist(p1, q1, p2, q2):
    """Minimum distance between segments [p1,q1] and [p2,q2] (Ericson 5.1.9)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a <= 1e-12 and e <= 1e-12:
        return float(np.linalg.norm(r))
    if a <= 1e-12:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e <= 1e-12:
            t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
        else:
            bb = d1 @ d2
            den = a * e - bb * bb
            s = np.clip((bb * f - c * e) / den, 0.0, 1.0) if den > 1e-12 else 0.0
            t = (bb * s + f) / e
            if t < 0.0:
                t, s = 0.0, np.clip(-c / a, 0.0, 1.0)
            elif t > 1.0:
                t, s = 1.0, np.clip((bb - c) / a, 0.0, 1.0)
    return float(np.linalg.norm((p1 + s * d1) - (p2 + t * d2)))


def pair_bound(regs_a, regs_b):
    """Best certified separation lower bound over region combinations.

    A region is (seg_p0, seg_p1, radius): a triangulated ball is a
    zero-length segment. Every combination yields a valid lower bound, so
    the tightest (largest) one counts."""
    best = None
    for pa, qa, ra in regs_a:
        for pb, qb, rb in regs_b:
            lb = seg_seg_dist(pa, qa, pb, qb) - ra - rb
            if best is None or lb > best:
                best = lb
    return max(best, 0.0)


def tick_regions(tracks, obs_rays, robot, k):
    """Feasible regions for one robot at one tick (ball or camera tubes)."""
    fix = tracks.get(robot, {}).get(k)
    if fix is not None:
        p = fix[0]
        return [(p, p, fix[2])], True
    return obs_rays.get((robot, k), []), False


def audit_pair(ta_name, tb_name, tracks, obs_rays, t0, t1, b):
    k0, k1 = round(t0 * 10), round(t1 * 10)
    n_ticks = k1 - k0 + 1
    bound = {}      # tick -> (lb, stereo?, observed separation or None)
    for k in range(k0, k1 + 1):
        ra, sa = tick_regions(tracks, obs_rays, ta_name, k)
        rb, sb = tick_regions(tracks, obs_rays, tb_name, k)
        if not ra or not rb:
            continue
        lb = pair_bound(ra, rb)
        d = (float(np.linalg.norm(ra[0][0] - rb[0][0]))
             if sa and sb else None)
        bound[k] = (lb, sa and sb, d)
    out = {"co_ticks": sum(1 for v in bound.values() if v[1]),
           "seen_ticks": len(bound),
           "coverage": round(len(bound) / n_ticks, 3)}
    v_rel = 2 * b.v_max
    if not bound:
        out.update({"min_seen_m": None, "min_bound_m": None,
                    "excluded_s": 0.0, "candidate_s": 0.0,
                    "unverifiable_s": round(n_ticks * DT, 1),
                    "gaps": 1, "uncleared_gaps": 1, "worst_gap": None})
        return out
    ks = sorted(bound)
    gaps = []
    if ks[0] > k0:
        gaps.append((k0, ks[0], None, bound[ks[0]][0]))        # open start
    for a, c in zip(ks, ks[1:]):
        if c - a > 1:
            gaps.append((a, c, bound[a][0], bound[c][0]))
    if ks[-1] < k1:
        gaps.append((ks[-1], k1, bound[ks[-1]][0], None))      # open end
    cleared = unver = 0.0
    unver_gaps = 0
    worst = None
    for a, c, d0, d1 in gaps:
        T = (c - a) * DT
        ok = (d0 is not None and d1 is not None
              and (d0 + d1 - v_rel * T) / 2 > b.d_min)
        if ok:
            cleared += T
        else:
            unver += T
            unver_gaps += 1
            if worst is None or T > worst[1]:
                worst = (a * DT, T)
    excl_ticks = sum(1 for v in bound.values() if v[0] > b.d_min)
    cand_ticks = len(bound) - excl_ticks
    seen = [v[2] for v in bound.values() if v[2] is not None]
    cand_worst = min((v[0], k) for k, v in bound.items())
    out.update({
        "min_seen_m": round(min(seen), 3) if seen else None,
        "min_bound_m": round(min(v[0] for v in bound.values()), 3),
        "excluded_s": round(excl_ticks * DT + cleared, 1),
        "candidate_s": round(cand_ticks * DT, 1),
        "unverifiable_s": round(unver, 1),
        "gaps": len(gaps), "uncleared_gaps": unver_gaps,
        "worst_gap": None if worst is None else
        {"t_ref_s": round(worst[0], 1), "dur_s": round(worst[1], 1)},
        "worst_candidate": None if cand_ticks == 0 else
        {"t_ref_s": round(cand_worst[1] * DT, 1),
         "bound_m": round(cand_worst[0], 3)}})
    return out


def main():
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    pem = json.loads((ROOT / "tracks/pair_error_model.json").read_text())
    mono_e = {h: {c: v["p95_m"] for c, v in cams.items()}
              for h, cams in pem["mono_ray_perp_error_m"].items()}
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    K, D, rig_cams = load_rig(ROOT / "rigs/vej02_rig_solution.json")
    lo, hi = flight_volume_box()
    out = {"d_min_m": b.d_min, "v_rel_bound_mps": 2 * b.v_max,
           "flight_volume_lo_m": [round(x, 3) for x in lo],
           "flight_volume_hi_m": [round(x, 3) for x in hi],
           "mono_ray_perp_p95_m": mono_e, "parabolas": {}}
    tot = {"excluded_s": 0.0, "candidate_s": 0.0, "unverifiable_s": 0.0,
           "window_s": 0.0}
    print(f"{'par':>3} {'pair':<22} {'cover':>6} {'min seen':>9} {'min bd':>7} "
          f"{'EXCL':>7} {'CAND':>7} {'UNVERIF':>8}")
    for para in table["parabolas"]:
        n = para["parabola"]
        half = para["half"]
        tracks = load_tracks(n, b)
        t0, t1 = para["ref_start_s"], para["ref_end_s"]
        k0, k1 = round(t0 * 10), round(t1 * 10)
        offsets = sync["halves"][half]["offsets_s"]
        obs = {}
        for cam in CAMS:
            o = load_obs(para, cam, offsets[cam]["offset"], "output/vej02_dense")
            if o is not None:
                obs[cam] = o
        seen_tags = robots_with_detections(n)
        # a mask-only robot joins the pair universe only if the (strictly
        # gated) tag detector also saw it in this parabola: a SAM2 label with
        # no track and no tag sighting is plausibly a mislabeled mask
        mask_names = (set().union(*[set(o) for o in obs.values()])
                      if obs else set())
        names = set(tracks) | (mask_names & seen_tags)
        # camera-ray tubes per (robot, tick), for ticks without a 3D fix
        obs_rays = defaultdict(list)
        for robot in names:
            fixes = tracks.get(robot, {})
            for k in range(k0, k1 + 1):
                if k in fixes:
                    continue
                t = k * DT
                for cam, o in obs.items():
                    if robot not in o:
                        continue
                    px = nearest(o[robot], t)
                    if px is None:
                        continue
                    orig, dirn = make_ray(K, D, *rig_cams[half][cam], px)
                    sr = clip_ray(orig, dirn, lo, hi)
                    if sr is None:
                        continue
                    obs_rays[(robot, k)].append(
                        (orig + sr[0] * dirn, orig + sr[1] * dirn,
                         mono_e[half].get(cam, 1.0)))
        observed = {r for r in names
                    if tracks.get(r) or any((r, k) in obs_rays
                                            for k in range(k0, k1 + 1))}
        unseen = sorted(seen_tags - observed)
        entry = {"window_s": round(t1 - t0, 1), "robots": sorted(observed),
                 "tag_seen_but_unobserved": unseen, "pairs": {}}
        for ra, rb in combinations(sorted(observed), 2):
            r = audit_pair(ra, rb, tracks, obs_rays, t0, t1, b)
            entry["pairs"][f"{ra} | {rb}"] = r
            for kk in ("excluded_s", "candidate_s", "unverifiable_s"):
                tot[kk] += r[kk]
            tot["window_s"] += t1 - t0
            print(f"{n:3d} {ra.split(' ')[0]+'-'+rb.split(' ')[0]:<22} "
                  f"{100*r['coverage']:5.1f}% "
                  f"{r['min_seen_m'] if r['min_seen_m'] is not None else float('nan'):9.3f} "
                  f"{r['min_bound_m'] if r['min_bound_m'] is not None else float('nan'):7.3f} "
                  f"{r['excluded_s']:6.1f}s {r['candidate_s']:6.1f}s "
                  f"{r['unverifiable_s']:7.1f}s")
        if unseen:
            print(f"    !! tag-seen but never observed by any camera: "
                  f"{', '.join(u.split(' ')[0] for u in unseen)}")
        out["parabolas"][n] = entry
    w = max(tot["window_s"], 1)
    print(f"\npair-seconds  EXCLUDED (contact ruled out): "
          f"{tot['excluded_s']:.0f} of {w:.0f} ({100*tot['excluded_s']/w:.0f}%)")
    print(f"pair-seconds  CANDIDATE (in view, not excluded): "
          f"{tot['candidate_s']:.0f} of {w:.0f} ({100*tot['candidate_s']/w:.0f}%)")
    print(f"pair-seconds  UNVERIFIABLE (blind, cannot be cleared): "
          f"{tot['unverifiable_s']:.0f} of {w:.0f} ({100*tot['unverifiable_s']/w:.0f}%)")
    out["totals"] = {k: round(v, 1) for k, v in tot.items()}
    path = ROOT / "safety/out_flight_replay/collision_audit.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
