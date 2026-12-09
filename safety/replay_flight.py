"""Replay the real VEJ02 flight tracks through a safety filter.

Feeds the whole-robot 3D tracks (tracks/vej02_tracks/, 10 Hz, world frame)
into a filter exactly as the simulator would: measured positions arrive as
camera fixes, gaps grow since_seen, the filter runs its own velocity
estimator, ODD monitor, and pairwise barriers. Reports, per parabola:

  - real minimum pair distance and failure-set entries (d_min, d_min + e_pair)
  - fraction of control periods the filter was in ODD exit (robot unseen
    > T_max with our real camera coverage)
  - thrust denial rate under the conservative assumption that every active
    robot requests thrust every period (drifters never do)
  - the filter's minimum coast barrier h and whether it went negative
    before each real close approach

Headings are unknown from vision, so thrust reachability grows isotropically
(the conservative branch of robot_ball). World -> box transform puts the
arena in [0, box] coordinates; points outside (real escapes) hit the
filter's near-net branch, which is the conservative path.

Usage:
    python safety/replay_flight.py                 # all parabolas, coast filter
    python safety/replay_flight.py --filter reach --parabola 6
    python safety/replay_flight.py --filter evade --parabola 7 --source multicam
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
from common import Bounds  # noqa: E402
from coast_filter import CoastFilter  # noqa: E402

ERR = ROOT / "tracks/error_model.json"
TRACKS = ROOT / "tracks/vej02_tracks"
DRIFTERS = ("Barbie (Z6)", "Frozen (Z9)")
# world frame (tag0 corner, y negative into the arena) -> box frame [0, BOX]
OFFSET = np.array([0.35, 2.00, 0.20])
BOX = (2.30, 2.00, 2.20)
DT = 0.1
MIN_PTS = 20


FILTERS = ("coast", "coast_strict", "reach", "reach_strict", "fleet", "fleet_strict", "priority", "evade", "evade_hj")


def fleet_thrust():
    """Measured thrust (N) by robot label, 0 for the drifters."""
    fleet = json.loads((ROOT / "rigs/zerog_fleet.json").read_text())["robots"]
    return {f"{r['name']} ({r['id']})": (r["measured_thrust_mN"] or 0.0) * 1e-3 for r in fleet}


def make_filter(name, b, n, robots=None):
    kw = dict(arena=BOX, radius=0.0451)
    if name in ("coast", "coast_strict"):
        return CoastFilter(b, n, best_effort=name == "coast", **kw)
    if name in ("reach", "reach_strict"):
        from reach_filter import ReachFilter
        return ReachFilter(b, n, best_effort=name == "reach", **kw)
    if name in ("fleet", "fleet_strict"):
        from fleet_filter import FleetFilter
        return FleetFilter(b, n, best_effort=name == "fleet", **kw)
    if name == "priority":
        from priority_filter import PriorityFilter
        return PriorityFilter(b, n, **kw)
    if name in ("evade", "evade_hj"):
        from evade_filter import EvadeFilter
        cls = EvadeFilter
        if name == "evade_hj":
            from evade_hj import EvadeHJFilter as cls
        th = fleet_thrust()
        thrust = [0.0 if rob in DRIFTERS else th.get(rob, 0.014) for rob in robots]
        return cls(b, n, thrust_n=thrust, **kw)
    raise ValueError(name)


# six-camera product tiers -> the filter's two camera classes. interp rows are
# not measurements (the robot was unseen) and are dropped, so since_seen grows.
MULTICAM_TIER = {"stereo_rod": "trusted", "stereo_mixed": "trusted",
                 "stereo_polka": "low_trust", "pnp": "low_trust", "single_ray": "low_trust"}


def load_parabola(n, source="legacy"):
    """{robot: {tick (0.1 s): (p_box, tier)}}. The multicam product is 25 Hz; the
    last fix inside each 0.1 s control period is what a live filter would hold."""
    if source == "legacy":
        path = TRACKS / f"p{n:02d}.csv"
    else:
        path = ROOT / f"output/p{n:02d}_multicam/poses3d.csv"
    if not path.exists():
        return None
    by = defaultdict(dict)
    for r in sorted(csv.DictReader(open(path)), key=lambda r: float(r["t_ref_s"])):
        tier = r.get("tier", "trusted")
        if source != "legacy":
            tier = MULTICAM_TIER.get(tier)
            if tier is None:
                continue
        by[r["robot"]][int(np.ceil(round(float(r["t_ref_s"]) * 10, 6)))] = (
            np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]) + OFFSET, tier)
    return {rob: pts for rob, pts in by.items() if len(pts) >= MIN_PTS}


def replay(n, para, filt_name, b, source="legacy"):
    tracks = load_parabola(n, source)
    if not tracks or len(tracks) < 2:
        return None
    robots = sorted(tracks)
    N = len(robots)
    filt = make_filter(filt_name, b, N, robots)
    firing = np.array([rob not in DRIFTERS for rob in robots])
    ticks = sorted({t for pts in tracks.values() for t in pts})
    t0, t1 = ticks[0], ticks[-1]

    # Before a robot's first fix the filter is blind to it (since_seen > T_max
    # -> ODD all-coast), which is the honest live behaviour; seed p_hat with
    # the first fix so the arrays are well-formed.
    p_hat = np.array([tracks[rob][min(tracks[rob])][0] for rob in robots])
    tier = ["trusted"] * N
    since = np.full(N, 10.0)
    denied = odd = steps = 0
    h_min = np.inf
    h_neg_times = []
    evades = []
    odd_events = []            # (t, cause) at each ODD-exit onset
    was_odd = False
    exits = {}                 # robot -> first fix outside the box by > 0.05 m, max excursion
    real_min = (np.inf, None, None)
    entries_hard = defaultdict(int)
    entries_obs = defaultdict(int)
    below_hard = defaultdict(bool)
    below_obs = defaultdict(bool)

    for tt in range(t0, t1 + 1):
        t = tt / 10.0
        seen = np.zeros(N, bool)
        for i, rob in enumerate(robots):
            fix = tracks[rob].get(tt)
            if fix is not None:
                p_hat[i], tier[i] = fix
                since[i], seen[i] = 0.0, True
        s = SimpleNamespace(t=t, p_hat=p_hat.copy(), since_seen=since.copy(),
                            seen=seen, tier=list(tier),
                            heading=[None] * N, mode=np.zeros(N, int),
                            firing=firing.copy())
        out = filt(None, s)
        steps += 1
        for i in np.flatnonzero(seen):
            exc = float(np.maximum(p_hat[i] - np.array(BOX), -p_hat[i]).max())
            if exc > 0.05:
                e = exits.setdefault(robots[i], {"t_first": round(t, 1), "max_excursion_m": 0.0, "fixes": 0})
                e["max_excursion_m"] = round(max(e["max_excursion_m"], exc), 2)
                e["fixes"] += 1
        if filt._odd_active and not was_odd:
            odd_events.append((round(t, 1), filt._odd_cause))
        was_odd = filt._odd_active
        if filt._odd_active:
            odd += 1
        else:
            denied += int((firing & ~out["thrust_allowed"]).sum())
            if filt_name.startswith("reach"):  # coast-coast barrier between i and j
                h = min((filt.pair_h(i, j, False, False)
                         for i in range(N) for j in range(i + 1, N)), default=np.inf)
            else:  # every ball-based filter exposes the coast balls
                h = min((filt.pair_h(filt.balls0[i], filt.balls0[j])
                         for i in range(N) for j in range(i + 1, N)), default=np.inf)
            cmd = out.get("command_evade")
            if cmd is not None:
                evades += [(round(t, 1), robots[i]) for i in np.flatnonzero(~np.isnan(cmd[:, 0]))]
            h_min = min(h_min, h)
            if h <= 0:
                h_neg_times.append(t)
        # ground truth from simultaneous trusted fixes (low-trust are ~10 cm)
        for i in range(N):
            for j in range(i + 1, N):
                if seen[i] and seen[j] and tier[i] == tier[j] == "trusted":
                    d = float(np.linalg.norm(p_hat[i] - p_hat[j]))
                    if d < real_min[0]:
                        real_min = (d, robots[i], robots[j])
                    if d < b.d_min and not below_hard[(i, j)]:
                        entries_hard[(i, j)] += 1
                    if d < b.d_min + b.e_pair["trusted"] and not below_obs[(i, j)]:
                        entries_obs[(i, j)] += 1
                    below_hard[(i, j)] = d < b.d_min
                    below_obs[(i, j)] = d < b.d_min + b.e_pair["trusted"]
        since += DT

    n_active = max(int(firing.sum()), 1)
    return {"robots": robots, "steps": steps, "odd_frac": round(odd / max(steps, 1), 3),
            "denied_per_period": round(denied / (max(steps - odd, 1) * n_active), 3),
            "min_pair_m": round(real_min[0], 3), "min_pair": real_min[1:],
            "entries_d_min": int(sum(entries_hard.values())),
            "entries_observable": int(sum(entries_obs.values())),
            "filter_h_min_m": round(float(h_min), 3) if np.isfinite(h_min) else None,
            "h_negative_s": round(0.1 * len(h_neg_times), 1),
            "evade_commands": evades, "odd_events": odd_events, "box_exits": exits,
            "stats": {k: int(v) for k, v in filt.stats.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter", default="coast", choices=list(FILTERS))
    ap.add_argument("--parabola", type=int)
    ap.add_argument("--out", default="safety/out_flight_replay")
    ap.add_argument("--workspace-margin", type=float, default=None,
                    help="ODD workspace monitor: trip when a fix is this far (m) outside the box")
    ap.add_argument("--wall-growth", choices=["full", "restitution"], default="full",
                    help="frozen-set growth after a possible net contact (coast_filter.py)")
    ap.add_argument("--reach", choices=["ball", "segment"], default="ball",
                    help="reachable-set shape of the ball-based filters (coast_filter.py)")
    ap.add_argument("--source", default="legacy", choices=["legacy", "multicam"],
                    help="legacy: tracks/vej02_tracks (10 Hz, rod-pair stereo); "
                         "multicam: output/pNN_multicam/poses3d.csv (25 Hz, six cameras)")
    args = ap.parse_args()
    b = Bounds.from_error_model(ERR, workspace_margin_m=args.workspace_margin, reach=args.reach, wall_growth=args.wall_growth)
    results = {}
    print(f"{'par':>3} {'robots':>6} {'steps':>5} {'ODD%':>5} {'deny/ctl':>8} "
          f"{'min pair':>8} {'h_min':>6} {'h<0 s':>6}")
    for n in range(16):
        if args.parabola is not None and n != args.parabola:
            continue
        r = replay(n, None, args.filter, b, args.source)
        if r is None:
            continue
        results[n] = r
        print(f"{n:3d} {len(r['robots']):6d} {r['steps']:5d} {100*r['odd_frac']:5.1f} "
              f"{r['denied_per_period']:8.3f} {r['min_pair_m']:8.3f} "
              f"{r['filter_h_min_m'] if r['filter_h_min_m'] is not None else float('nan'):6.2f} "
              f"{r['h_negative_s']:6.1f}")
    mins = [r["min_pair_m"] for r in results.values()]
    print(f"\nclosest real approach across flight: {min(mins):.3f} m "
          f"(d_min {b.d_min} m, observable bound {b.d_min + b.e_pair['trusted']:.3f} m)")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    name = f"replay_{args.filter}" + ("" if args.source == "legacy" else "_multicam") + \
        ("" if args.workspace_margin is None else f"_ws{args.workspace_margin:g}") + \
        ("" if args.reach == "ball" else f"_{args.reach}") + \
        ("" if args.wall_growth == "full" else "_oldwall")
    (out / f"{name}.json").write_text(json.dumps(
        {"filter": args.filter, "source": args.source, "box": BOX, "offset": OFFSET.tolist(),
         "parabolas": results}, indent=1))
    print(f"-> {out}/{name}.json")


if __name__ == "__main__":
    main()
