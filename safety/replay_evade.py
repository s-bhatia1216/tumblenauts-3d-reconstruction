"""Filter E (commanded evasive tumble) on the real VEJ02 tracks.

Two questions about a real close approach (default: p07, Wakanda into the
net-pinned Pembroke at +3.5 s into 0g, six-camera product):

  1. In the loop: fed the real fixes exactly as replay_flight.py does, when
     would Filter E have commanded an evade, for which robot, and how long
     before the contact?  (available lead time)

  2. Counterfactual: from the REAL state at a command time, let the evading
     robot follow the maneuver model -- coast for reorient_s while the
     flywheels slew, burn for burn_s at that robot's MEASURED thrust along the
     commanded direction (reached only to within cone_deg), then coast with
     quadratic drag -- while every other robot follows its recorded track.
     Sweep the command lead time and the burn length to find the lead time
     the maneuver NEEDS to keep the pair outside d_min.  (required lead time)

Available vs required lead time is the verdict on whether the evade filter,
as parameterised, could have prevented this contact.

Caveats: the other robots' recorded tracks after the real contact include
the impact (Pembroke was net-pinned and nearly static, so the effect is
small here); heading error is sampled uniformly inside the cone; walls are
inelastic clips of the arena box; the evader's initial velocity is the
smoother's velocity from poses3d.csv.

Usage:
    python safety/replay_evade.py --parabola 7 --pair "Wakanda (Z4)" "Pembroke (Z3)"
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
from evade_filter import EvadeFilter  # noqa: E402
from replay_flight import BOX, DRIFTERS, DT, ERR, OFFSET, load_parabola  # noqa: E402

MASS_KG = 0.16
RADIUS = 0.0451
MAX_GAP_S = 0.2           # interpolate recorded tracks across gaps up to this


def fleet_thrust():
    fleet = json.loads((ROOT / "rigs/zerog_fleet.json").read_text())["robots"]
    return {f"{r['name']} ({r['id']})": (r["measured_thrust_mN"] or 0.0) for r in fleet}


def dense_tracks(n):
    """{robot: (t, P box-frame (k,3), V (k,3))} from the 25 Hz six-camera product."""
    path = ROOT / f"output/p{n:02d}_multicam/poses3d.csv"
    by = defaultdict(list)
    for r in csv.DictReader(open(path)):
        if r["tier"] == "interp":
            continue
        by[r["robot"]].append((float(r["t_ref_s"]),
                               float(r["x_m"]), float(r["y_m"]), float(r["z_m"]),
                               float(r["vx_mps"]), float(r["vy_mps"]), float(r["vz_mps"])))
    out = {}
    for rob, rows in by.items():
        a = np.array(sorted(rows))
        out[rob] = (a[:, 0], a[:, 1:4] + OFFSET, a[:, 4:7])
    return out


def at(track, t):
    """Position (and velocity) interpolated at t, or None in a gap / outside."""
    ts, P, V = track
    k = np.searchsorted(ts, t)
    if k == 0 or k >= len(ts):
        return None
    if ts[k] - ts[k - 1] > MAX_GAP_S:
        return None
    w = (t - ts[k - 1]) / (ts[k] - ts[k - 1])
    return P[k - 1] * (1 - w) + P[k] * w, V[k - 1] * (1 - w) + V[k] * w


def pair_min(dense, a, b, t0=None, t1=None):
    ta, Pa, _ = dense[a]
    best = (np.inf, None)
    for t, p in zip(ta, Pa):
        if (t0 is not None and t < t0) or (t1 is not None and t > t1):
            continue
        q = at(dense[b], t)
        if q is None:
            continue
        d = float(np.linalg.norm(p - q[0]))
        if d < best[0]:
            best = (d, float(t))
    return best


# ------------------------------------------------------------------ part 1
def replay_inloop(n, b, reorient_s, cone_deg, burn_s, filter_name="evade"):
    tracks = load_parabola(n, "multicam")
    robots = sorted(tracks)
    N = len(robots)
    th = fleet_thrust()
    thrust = [0.0 if rob in DRIFTERS else th[rob] * 1e-3 for rob in robots]
    cls = EvadeFilter
    if filter_name == "evade_hj":
        from evade_hj import EvadeHJFilter as cls
    filt = cls(b, N, arena=BOX, radius=RADIUS, reorient_s=reorient_s,
               cone_deg=cone_deg, burn_s=burn_s, thrust_n=thrust, mass_kg=MASS_KG)
    firing = np.array([rob not in DRIFTERS for rob in robots])
    ticks = sorted({t for pts in tracks.values() for t in pts})
    p_hat = np.array([tracks[rob][min(tracks[rob])][0] for rob in robots])
    tier = ["trusted"] * N
    since = np.full(N, 10.0)
    mode = np.zeros(N, int)
    mode_left = np.zeros(N)
    events, odd, steps = [], 0, 0
    h_by_t = {}
    for tt in range(ticks[0], ticks[-1] + 1):
        t = tt / 10.0
        seen = np.zeros(N, bool)
        for i, rob in enumerate(robots):
            fix = tracks[rob].get(tt)
            if fix is not None:
                p_hat[i], tier[i] = fix
                since[i], seen[i] = 0.0, True
        s = SimpleNamespace(t=t, p_hat=p_hat.copy(), since_seen=since.copy(), seen=seen,
                            tier=list(tier), heading=[None] * N, mode=mode.copy(),
                            firing=firing.copy())
        out = filt(None, s)
        steps += 1
        if filt._odd_active:
            odd += 1
        else:
            h_by_t[round(t, 1)] = min((filt.pair_h(filt.balls0[i], filt.balls0[j])
                                       for i in range(N) for j in range(i + 1, N)), default=np.inf)
        cmd = out.get("command_evade")
        if cmd is not None:
            for i in np.flatnonzero(~np.isnan(cmd[:, 0])):
                events.append({"t_ref_s": round(t, 2), "robot": robots[i],
                               "direction_box": [round(float(x), 3) for x in cmd[i]]})
                mode[i], mode_left[i] = 2, reorient_s          # slewing: coasts by command
        mode_left -= DT
        mode[mode_left <= 0] = 0
        since += DT
    return {"robots": robots, "steps": steps, "odd_frac": round(odd / max(steps, 1), 3),
            "stats": {k: int(v) for k, v in filt.stats.items()}, "evade_events": events,
            "h_by_t": h_by_t}


# ------------------------------------------------------------------ part 2
def cone_dirs(d, cone_deg, k, rng):
    """d itself plus k directions uniformly inside the cone of half-angle cone_deg."""
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a); u /= np.linalg.norm(u)
    w = np.cross(d, u)
    out = [d]
    cmin = np.cos(np.radians(cone_deg))
    for _ in range(k):
        ct = 1 - rng.random() * (1 - cmin)
        st = np.sqrt(1 - ct ** 2)
        ph = rng.random() * 2 * np.pi
        out.append(ct * d + st * (np.cos(ph) * u + np.sin(ph) * w))
    return np.array(out)


def rollout(dense, evader, t_cmd, thrust_mN, b, reorient_s, burn_s, cone_deg, others,
            n_samples=64, seed=0, horizon_after_s=3.0, t_contact=None, direction=None):
    """Min separation evader-vs-each-other over [t_cmd, t_cmd + reorient + burn + horizon]
    for the exact commanded direction and for sampled headings inside the cone.
    direction: the heading the filter issued (box frame); None = away from the
    nearest other robot (Filter E v2's rule, used for the lead-time sweep)."""
    st = at(dense[evader], t_cmd)
    if st is None:
        return None
    p0, v0 = st
    if direction is None:
        # commanded direction: away from the nearest other robot (as Filter E v2 does)
        near = None
        for o in others:
            q = at(dense[o], t_cmd)
            if q is None:
                continue
            d = np.linalg.norm(p0 - q[0])
            if near is None or d < near[0]:
                near = (d, q[0])
        if near is None:
            return None
        direction = p0 - near[1]
    direction = np.asarray(direction, float)
    rng = np.random.default_rng(seed)
    dirs = cone_dirs(direction, cone_deg, n_samples, rng)
    a_burn = thrust_mN * 1e-3 / MASS_KG
    t_end = t_cmd + reorient_s + burn_s + horizon_after_s
    if t_contact is not None:                   # always judge through the real contact
        t_end = max(t_end, t_contact + 1.0)
    lo, hi = np.full(3, RADIUS), np.array(BOX) - RADIUS
    # Superposition: the evader follows its RECORDED track (which already contains
    # residual g, drag, hand pushes and bounces) plus the displacement the burn
    # adds: dv = a_burn * burn time along the heading, dp = its integral. Coasting
    # from the same state is then the recorded track itself. Valid while dp is small
    # against the scene (centimetres here); a bounce would re-time slightly.
    ts, P, _ = dense[evader]
    sel = (ts >= t_cmd) & (ts <= t_end)
    tt, PP = ts[sel], P[sel]
    tau = tt - t_cmd
    tb = np.clip(tau - reorient_s, 0.0, burn_s)                     # burn time elapsed
    disp = a_burn * (0.5 * tb ** 2 + burn_s * np.maximum(tau - reorient_s - burn_s, 0.0))
    others_at = {o: [at(dense[o], t) for t in tt] for o in others}
    mins = []                                   # sample 0 = coast only (= recorded)
    for d in np.vstack([np.zeros(3), dirs]):
        pe = np.clip(PP + np.outer(disp, d), lo, hi)
        best = np.inf
        for o in others:
            for k, q in enumerate(others_at[o]):
                if q is not None:
                    best = min(best, float(np.linalg.norm(pe[k] - q[0])))
        mins.append(best)
    mins = np.array(mins)
    return {"min_sep_coast_m": round(float(mins[0]), 3),
            "min_sep_exact_m": round(float(mins[1]), 3),
            "min_sep_cone_p05_m": round(float(np.percentile(mins[2:], 5)), 3),
            "frac_cone_clear": round(float(np.mean(mins[2:] > b.d_min)), 2),
            "disp_at_end_m": round(float(disp[-1]), 3) if len(disp) else None,
            "speed_at_cmd_mps": round(float(np.linalg.norm(v0)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, default=7)
    ap.add_argument("--pair", nargs=2, default=["Wakanda (Z4)", "Pembroke (Z3)"])
    ap.add_argument("--reorient", type=float, default=1.0)
    ap.add_argument("--cone", type=float, default=30.0)
    ap.add_argument("--burn", type=float, default=1.0, help="burn length the in-the-loop filter assumes")
    ap.add_argument("--burns", nargs="*", type=float, default=[0.5, 1.0, 2.0, 4.0, 8.0])
    ap.add_argument("--leads", nargs="*", type=float, default=[1, 2, 3, 4, 5, 6, 8, 10, 12])
    ap.add_argument("--out", default="safety/out_flight_replay")
    ap.add_argument("--filter", default="evade", choices=["evade", "evade_hj"],
                    help="in-the-loop filter: E v2 (away from the nearest robot) or E-HJ (value-function heading)")
    ap.add_argument("--wall-growth", choices=["full", "restitution"], default="full",
                    help="frozen-set growth after a possible net contact (coast_filter.py)")
    ap.add_argument("--reach", choices=["ball", "segment"], default="ball",
                    help="reachable-set shape of the in-the-loop filter (coast_filter.py)")
    args = ap.parse_args()
    b = Bounds.from_error_model(ERR, reach=args.reach, wall_growth=args.wall_growth)
    n = args.parabola
    dense = dense_tracks(n)
    thrust = fleet_thrust()
    a, c = args.pair
    d_contact, t_contact = pair_min(dense, a, c)
    print(f"p{n:02d} {a} | {c}: recorded minimum {d_contact:.3f} m at t_ref {t_contact:.2f} s "
          f"(d_min {b.d_min:.4f} m)")

    # -- part 1
    loop = replay_inloop(n, b, args.reorient, args.cone, args.burn, args.filter)
    ev = loop["evade_events"]
    before = [e for e in ev if e["t_ref_s"] <= t_contact and e["robot"] in (a, c)]
    print(f"\nFilter {'E-HJ' if args.filter == 'evade_hj' else 'E v2'} in the loop: {loop['steps']} periods, ODD exit {100*loop['odd_frac']:.0f} %, "
          f"stats {loop['stats']}")
    print(f"  evade commands: {len(ev)} total, {len(before)} for the pair before the contact")
    for e in before[:8]:
        print(f"    t_ref {e['t_ref_s']:7.2f}  ({t_contact - e['t_ref_s']:+.1f} s before)  {e['robot']}")
    available = (t_contact - before[0]["t_ref_s"]) if before else None
    # the maneuver the filter actually commanded, judged by the counterfactual
    commanded = []
    for e in before:
        r = rollout(dense, e["robot"], e["t_ref_s"], thrust[e["robot"]], b, args.reorient, args.burn,
                    args.cone, [x for x in dense if x != e["robot"]], t_contact=t_contact,
                    direction=e["direction_box"])
        if r is not None:
            commanded.append({"robot": e["robot"], "t_ref_s": e["t_ref_s"],
                              "lead_s": round(t_contact - e["t_ref_s"], 2), **r})
            print(f"    -> {e['robot']} evading from {e['t_ref_s']:.1f} s with a {args.burn} s burn: "
                  f"coast-only {r['min_sep_coast_m']:.3f} m, exact heading {r['min_sep_exact_m']:.3f} m, "
                  f"{int(100 * r['frac_cone_clear'])} % of cone headings clear d_min")
    # when did the pair's coast barrier first go negative?
    neg = [t for t, h in sorted(loop["h_by_t"].items()) if h <= 0 and t <= t_contact]
    print(f"  coast barrier first <= 0 at t_ref {neg[0]:.1f} s ({t_contact - neg[0]:.1f} s before contact)"
          if neg else "  coast barrier never <= 0 before the contact")

    # -- part 2
    others_of = {a: [r for r in dense if r != a], c: [r for r in dense if r != c]}
    sweep = {}
    print(f"\nCounterfactual rollouts (reorient {args.reorient} s, cone {args.cone} deg, "
          f"measured thrust {a} {thrust[a]} mN, {c} {thrust[c]} mN):")
    print(f"  min separation to any robot over the maneuver horizon; actual = recorded track")
    for evader in (a, c):
        print(f"\n  evader {evader}")
        print(f"  {'burn s':>6} | " + " ".join(f"{'lead ' + str(L) + 's':>14}" for L in args.leads))
        for burn in args.burns:
            cells = []
            for L in args.leads:
                r = rollout(dense, evader, t_contact - L, thrust[evader], b, args.reorient, burn,
                            args.cone, others_of[evader], t_contact=t_contact)
                sweep[f"{evader}|burn{burn}|lead{L}"] = r
                cells.append("        no state   " if r is None else
                             f"{r['min_sep_coast_m']:.2f}|{r['min_sep_exact_m']:.2f}/{r['min_sep_cone_p05_m']:.2f} {int(100*r['frac_cone_clear']):3d}%")
            print(f"  {burn:6.1f} | " + " ".join(f"{x:>19}" for x in cells))
        spd = [sweep.get(f"{evader}|burn{args.burns[0]}|lead{L}") for L in args.leads]
        print("  speed at command (m/s): " + "  ".join(f"{L}s:{(r['speed_at_cmd_mps'] if r else float('nan')):.2f}" for L, r in zip(args.leads, spd)))
        print("  cell = coast-only min sep | exact-heading min sep / worst-5 % of cone, and % of cone headings > d_min")

    # required lead time per burn: smallest lead at which the EVADE clears (95 % of
    # headings) while coasting from the same state would not -- cells where coasting
    # already clears say nothing about the maneuver
    required, coast_clears = {}, {}
    for evader in (a, c):
        for burn in args.burns:
            req, cc = None, []
            for L in args.leads:
                r = sweep.get(f"{evader}|burn{burn}|lead{L}")
                if not r:
                    continue
                if r["min_sep_coast_m"] > b.d_min:
                    cc.append(L)
                elif r["frac_cone_clear"] >= 0.95 and req is None:
                    req = L
            required[f"{evader}|burn{burn}"] = req
            coast_clears[f"{evader}|burn{burn}"] = cc
    print("\nLead time at which the evade (not mere coasting) clears the contact, vs the lead the filter gave:")
    for k, v in required.items():
        print(f"  {k:28s} evade clears at lead {'never in sweep' if v is None else str(v) + ' s'};"
              f" coast-only already clears at {coast_clears[k] or 'none'};"
              f" filter gave {'none' if available is None else f'{available:.1f} s'}")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    tag = ("" if args.filter == "evade" else "_hj") + ("" if args.reach == "ball" else f"_{args.reach}") + \
        ("" if args.wall_growth == "full" else "_oldwall")
    (out / f"evade_p{n:02d}{tag}.json").write_text(json.dumps(
        {"parabola": n, "pair": [a, c], "recorded_min_m": round(d_contact, 3), "t_contact_s": t_contact,
         "params": {"reorient_s": args.reorient, "cone_deg": args.cone, "burn_s_in_loop": args.burn, "mass_kg": MASS_KG,
                    "thrust_mN": {a: thrust[a], c: thrust[c]}},
         "in_loop": {k: v for k, v in loop.items() if k != "h_by_t"},
         "available_lead_s": available, "commanded": commanded,
         "required_lead_s": required, "sweep": sweep}, indent=1))
    print(f"-> {out}/evade_p{n:02d}{tag}.json")


if __name__ == "__main__":
    main()
