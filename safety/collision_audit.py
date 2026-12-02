"""Did we see every possible collision? Audit the flight's pair coverage.

replay_flight.py scores a robot pair only at ticks where BOTH robots hold a
simultaneous trusted fix — precisely the moments the cameras could see. This
audit asks the opposite question for every 0g window: in the intervals where
a pair was NOT co-observed, can a collision (separation < d_min) be RULED
OUT, or not?

Per parabola, per robot pair, over [ref_start_s, ref_end_s]:

  observed   co-observed ticks (both tiers, 10 Hz); minimum separation with
             a worst-case lower bound: separation minus the SUM of the two
             points' own position-error bounds (the tracks' e95_m column,
             measured per camera-pair class in tracks/pair_error_model.json).
  blind      maximal intervals with no co-observation. For a gap of length T
             bracketed by separations d0 and d1, the closest the pair could
             have come unseen is (d0' + d1' - v_rel * T) / 2 with
             d0', d1' the error-reduced separations and v_rel = 2 * v_max
             (both robots closing at the model's speed bound). If that bound
             stays above d_min the gap is CLEARED; otherwise it is
             UNVERIFIABLE: a collision inside it cannot be excluded from
             vision alone. A gap touching the window edge has one free end
             and is never cleared (nothing bounds the approach).
  unseen     robots the tag detector saw in this parabola's rod footage that
             produced no usable track at all — pairs involving them are
             invisible to every number above.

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
from common import Bounds  # noqa: E402

TRACKS = ROOT / "tracks/vej02_tracks"
DT = 0.1


def load_tracks(n, b):
    path = TRACKS / f"p{n:02d}.csv"
    if not path.exists():
        return {}
    by = defaultdict(dict)
    for r in csv.DictReader(open(path)):
        tier = r.get("tier", "trusted")
        # per-point position-error bound: the e95_m column (own measured pair
        # class); rows from before that column fall back to the tier's pair-
        # distance error, halved to a position error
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


def audit_pair(ta, tb, t0, t1, b):
    """Coverage + blind-gap exclusion for one pair over [t0, t1]."""
    k0, k1 = round(t0 * 10), round(t1 * 10)
    sep = {}       # tick -> (separation, error-reduced separation)
    for k in range(k0, k1 + 1):
        fa, fb = ta.get(k), tb.get(k)
        if fa is None or fb is None:
            continue
        d = float(np.linalg.norm(fa[0] - fb[0]))
        e = fa[2] + fb[2]   # separation error <= sum of the two position errors
        sep[k] = (d, max(d - e, 0.0), fa[1] == fb[1] == "trusted")
    n_ticks = k1 - k0 + 1
    if not sep:
        return {"co_ticks": 0, "coverage": 0.0, "min_seen_m": None,
                "min_seen_lb_m": None, "cleared_s": 0.0,
                "unverifiable_s": round(n_ticks * DT, 1), "gaps": 1,
                "uncleared_gaps": 1}
    v_rel = 2 * b.v_max
    ks = sorted(sep)
    # blind intervals: before first co-fix, between co-fixes, after the last
    gaps = []
    if ks[0] > k0:
        gaps.append((k0, ks[0], None, sep[ks[0]][1]))           # open start
    for a, c in zip(ks, ks[1:]):
        if c - a > 1:
            gaps.append((a, c, sep[a][1], sep[c][1]))
    if ks[-1] < k1:
        gaps.append((ks[-1], k1, sep[ks[-1]][1], None))         # open end
    cleared = unver = 0.0
    unver_gaps = 0
    worst = None
    for a, c, d0, d1 in gaps:
        T = (c - a) * DT
        if d0 is None or d1 is None:
            ok = False                                           # one end free
        else:
            reach = (d0 + d1 - v_rel * T) / 2
            ok = reach > b.d_min
        if ok:
            cleared += T
        else:
            unver += T
            unver_gaps += 1
            if worst is None or T > worst[1]:
                worst = (a * DT, T)
    dmin = min(v[0] for v in sep.values())
    dmin_lb = min(v[1] for v in sep.values())
    return {"co_ticks": len(sep), "coverage": round(len(sep) / n_ticks, 3),
            "min_seen_m": round(dmin, 3), "min_seen_lb_m": round(dmin_lb, 3),
            "cleared_s": round(cleared, 1), "unverifiable_s": round(unver, 1),
            "gaps": len(gaps), "uncleared_gaps": unver_gaps,
            "worst_gap": None if worst is None else
            {"t_ref_s": round(worst[0], 1), "dur_s": round(worst[1], 1)}}


def main():
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    out = {"d_min_m": b.d_min, "v_rel_bound_mps": 2 * b.v_max,
           "e_pair_m": dict(b.e_pair), "parabolas": {}}
    tot_unver = tot_window = 0.0
    print(f"{'par':>3} {'pair':<24} {'cover':>6} {'min seen':>9} {'lower bd':>9} "
          f"{'cleared':>8} {'UNVERIF':>8}")
    for para in table["parabolas"]:
        n = para["parabola"]
        tracks = load_tracks(n, b)
        t0, t1 = para["ref_start_s"], para["ref_end_s"]
        seen_tags = robots_with_detections(n)
        tracked = set(tracks)
        unseen = sorted(seen_tags - tracked)
        entry = {"window_s": round(t1 - t0, 1), "tracked": sorted(tracked),
                 "tag_seen_but_untracked": unseen, "pairs": {}}
        for ra, rb in combinations(sorted(tracks), 2):
            r = audit_pair(tracks[ra], tracks[rb], t0, t1, b)
            entry["pairs"][f"{ra} | {rb}"] = r
            tot_unver += r["unverifiable_s"]
            tot_window += t1 - t0
            print(f"{n:3d} {ra.split(' ')[0]+'-'+rb.split(' ')[0]:<24} "
                  f"{100*r['coverage']:5.1f}% "
                  f"{r['min_seen_m'] if r['min_seen_m'] is not None else float('nan'):9.3f} "
                  f"{r['min_seen_lb_m'] if r['min_seen_lb_m'] is not None else float('nan'):9.3f} "
                  f"{r['cleared_s']:7.1f}s {r['unverifiable_s']:7.1f}s")
        if unseen:
            print(f"    !! tag-seen but never tracked: {', '.join(u.split(' ')[0] for u in unseen)}")
        if len(tracks) < 2 and seen_tags:
            print(f"{n:3d} (<2 tracked robots — every pair fully unverifiable; "
                  f"tags saw: {', '.join(s.split(' ')[0] for s in sorted(seen_tags))})")
        out["parabolas"][n] = entry
    print(f"\npair-seconds that cannot be cleared from vision alone: "
          f"{tot_unver:.0f} of {tot_window:.0f} ({100*tot_unver/max(tot_window,1):.0f}%)")
    path = ROOT / "safety/out_flight_replay/collision_audit.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
