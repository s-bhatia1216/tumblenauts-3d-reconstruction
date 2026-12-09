"""Monte Carlo evaluation of the safety filters against the no-filter baseline.

Every scenario runs the same seeds for each filter, so results are paired.
The failure set has two parts, both counted from the TRUE simulator state (the
filters only ever see the camera estimates):
  proximity   two robot centres closer than d_min
  awareness   a robot unseen by every camera for longer than T_max
failure entries / episode = proximity + awareness.

Scenarios
  nominal        microgravity, 3 robots, paper operating point (3.06 mN, r = 0.5)
  aggressive     max thrust 14 mN, r = 0.1 (runs almost always fire)
  dense          aggressive with 6 robots
  adversarial    aggressive, and every tumble aims at the nearest robot (falsification)
  onboard        aggressive, plus assumed onboard cameras filling blind spots
  out_of_odd     aggressive, camera errors x2 and blind spots x3 (beyond the measured ODD)
  arena          suspended robots (measured pendulum), aggressive thrust, 0.15 m starting swing
  flight         the ZeroG experiment as described in the ESDP: 3 actuated robots at their
                 bench-measured thrusts (1.1 / 1.0 / 0.9 gram-force) plus one passive
                 drifter, 20 s episodes (one parabola's microgravity phase)

Metrics per scenario and filter
  entries / episode     proximity entries (true distance < d_min)
  aware / episode       awareness entries (unseen > T_max)
  failures / episode    proximity + awareness
  episodes with entry   fraction of episodes with at least one proximity entry
  contacts / episode    physical contacts
  thrust denied         fraction of thrust requests the filter refused (cost of safety)
  coverage              fraction of 20 cm voxels visited (inspection performance, as in the paper)
  odd exits / episode   monitor trips (blind spot longer than T_max, or estimated
                        speed above v_max + nu); the response is all robots coast
  no safe action        filter steps where even coasting failed the check

Usage:
    python safety/evaluate.py --episodes 50 --seconds 180
    tail -f safety/out/evaluate.log
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "safety"))
from tumblesim import Config, Simulator  # noqa: E402
from common import Bounds  # noqa: E402
from coast_filter import CoastFilter  # noqa: E402

BLIND = "motion/blind_spots_2026-09-29.json"
ERR = "tracks/error_model.json"

SCENARIOS = {
    "nominal": dict(),
    "aggressive": dict(thrust_n=0.014, run_resistance=0.1),
    "dense": dict(thrust_n=0.014, run_resistance=0.1, n_robots=6),
    "adversarial": dict(thrust_n=0.014, run_resistance=0.1, heading_mode="adversarial"),
    "onboard": dict(thrust_n=0.014, run_resistance=0.1, onboard=True),
    "out_of_odd": dict(thrust_n=0.014, run_resistance=0.1, error_scale=2.0, blind_scale=3.0),
    "arena": dict(thrust_n=0.014, run_resistance=0.1, regime="arena"),
    # ESDP: up to 4 robots in the net, one unactuated drifter; measured thrust 0.9 to 1.1 g
    "flight": dict(thrust_n=(0.0108, 0.0098, 0.0088, 0.0), n_robots=4, run_resistance=0.1,
                   _seconds=20.0),
}


OVERRIDES = {}


def make_filter(name, cfg):
    if name == "none":
        return None
    b = Bounds.from_error_model(ERR, **{k: v for k, v in OVERRIDES.items() if k != "evade_burn_s"})
    if cfg.error_scale != 1.0:
        pass  # the filter keeps its ODD assumptions; out-of-ODD runs test what happens when they are wrong
    if name in ("coast", "coast_strict"):
        return CoastFilter(b, cfg.n_robots, arena=cfg.arena_m, radius=cfg.radius_m, best_effort=name == "coast")
    if name == "priority":
        from priority_filter import PriorityFilter
        return PriorityFilter(b, cfg.n_robots, arena=cfg.arena_m, radius=cfg.radius_m)
    if name in ("evade", "evade_hj"):
        from evade_filter import EvadeFilter
        cls = EvadeFilter
        if name == "evade_hj":
            from evade_hj import EvadeHJFilter as cls
        return cls(b, cfg.n_robots, arena=cfg.arena_m, radius=cfg.radius_m,
                   reorient_s=cfg.evade_reorient_s, cone_deg=cfg.evade_cone_deg,
                   burn_s=cfg.evade_burn_s, thrust_n=cfg.thrust_n, mass_kg=cfg.mass_kg)
    if name in ("fleet", "fleet_strict"):
        from fleet_filter import FleetFilter
        return FleetFilter(b, cfg.n_robots, arena=cfg.arena_m, radius=cfg.radius_m, best_effort=name == "fleet")
    if name in ("reach", "reach_strict"):
        from reach_filter import ReachFilter
        return ReachFilter(b, cfg.n_robots, arena=cfg.arena_m, radius=cfg.radius_m, best_effort=name == "reach")
    raise ValueError(name)


def coverage(p, box, voxel=0.2):
    idx = np.floor(p.reshape(-1, 3) / voxel).astype(int)
    n = np.ceil(np.array(box) / voxel).astype(int)
    idx = np.clip(idx, 0, n - 1)
    return len({tuple(x) for x in idx}) / float(np.prod(n))


def run_episode(scenario, filt_name, seed, seconds):
    t_max = OVERRIDES.get("T_max", Bounds.from_error_model(ERR).T_max)
    params = dict(SCENARIOS[scenario])
    seconds = params.pop("_seconds", seconds)
    if "evade_burn_s" in OVERRIDES:
        params["evade_burn_s"] = OVERRIDES["evade_burn_s"]
    cfg = Config(blind_spots_json=BLIND, error_model_json=ERR, seed=seed,
                 unseen_fail_s=t_max, **params)
    filt = make_filter(filt_name, cfg)
    sim = Simulator(cfg, policy=filt)
    log = sim.run(seconds, log_every=24)  # 10 Hz log
    box = cfg.arena_m if cfg.regime == "microgravity" else (cfg.arena_m[0], cfg.arena_m[1], 2.0)
    near = [e for e in sim.events if e[1] == "near"]
    horizon = OVERRIDES.get("horizon", Bounds().horizon)
    if filt is not None:
        causes = [filt.attribute(e[0], e[2], horizon) for e in near]
    else:
        causes = ["thrust" if e[3] <= horizon else "coast_only" for e in near]
    out = sim.summary() | {"closest_m": float(log["min_dist"].min()),
                           "coverage": coverage(log["p"], box),
                           "certified_entries": causes.count("certified"),
                           "best_effort_entries": causes.count("best_effort"),
                           "coast_entries": causes.count("coast_only"),
                           "thrust_entries": causes.count("thrust"),
                           "contact_speeds": [round(e[3], 4) for e in sim.events if e[1] == "contact"],
                           "entry_speeds": [round(e[4], 4) for e in near]}
    if filt is not None:
        st = filt.stats
        out |= {"denied_frac": st["denied"] / max(st["requests"], 1), "odd_exits": st["odd_exits"],
                "speed_exits": st.get("speed_exits", 0),
                "no_safe_action": st["no_safe_action"], "forced": st["forced"],
                "fallback_uncertified": st.get("fallback_uncertified", 0)}
    else:
        out |= {"denied_frac": 0.0, "odd_exits": 0, "speed_exits": 0, "no_safe_action": 0, "forced": 0}
    return out


def summarize(rows):
    a = lambda k: np.array([r[k] for r in rows], float)  # noqa: E731
    return {"episodes": len(rows), "entries_per_ep": float(a("d_min_entries").mean()),
            "aware_entries_per_ep": float(a("aware_entries").mean()),
            "failure_entries_per_ep": float((a("d_min_entries") + a("aware_entries")).mean()),
            "episodes_with_failure": float(((a("d_min_entries") + a("aware_entries")) > 0).mean()),
            "speed_exits_per_ep": float(a("speed_exits").mean()),
            "after_certified_burn": int(a("certified_entries").sum()),
            "after_best_effort_burn": int(a("best_effort_entries").sum()),
            "unfiltered_after_thrust": int(a("thrust_entries").sum()),
            "coast_only_entries": int(a("coast_entries").sum()),
            "episodes_with_entry": float((a("d_min_entries") > 0).mean()),
            "contacts_per_ep": float(a("contacts").mean()), "closest_m": float(a("closest_m").min()),
            "thrust_denied": float(a("denied_frac").mean()), "coverage": float(a("coverage").mean()),
            "odd_exits_per_ep": float(a("odd_exits").mean()), "no_safe_action": float(a("no_safe_action").sum()),
            "contact_speed_m_s": speed_stats([v for r in rows for v in r["contact_speeds"]]),
            "entry_closing_speed_m_s": speed_stats([v for r in rows for v in r["entry_speeds"]])}


def speed_stats(v):
    v = np.array(v, float)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90)),
            "max": float(v.max()), **{f"below_{int(t * 100)}cm_s": float((v < t).mean()) for t in (0.05, 0.10, 0.20)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    ap.add_argument("--filters", nargs="*", default=["none", "coast", "reach", "fleet"])
    ap.add_argument("--out", default="safety/out")
    ap.add_argument("--horizon", type=float)
    ap.add_argument("--nu", type=float)
    ap.add_argument("--evade-burn", type=float, help="burn length (s) of the commanded evade (sim and Filter E)")
    ap.add_argument("--reach", choices=["ball", "segment"], default=None,
                    help="reachable-set shape of the ball-based filters (coast_filter.py): isotropic drag "
                         "term (ball, default) or drag along -v only (segment)")
    ap.add_argument("--wall-growth", choices=["full", "restitution"], default=None,
                    help="growth of the frozen set after a possible net contact: full pre-bounce speed "
                         "(sound, default) or restitution x speed (midterm model; reproduces out_v2)")
    ap.add_argument("--save-episodes", action="store_true",
                    help="also store per-episode arrays in results.json (for error bars and paired tests)")
    args = ap.parse_args()
    if args.horizon:
        OVERRIDES["horizon"] = args.horizon
    if args.nu is not None:
        OVERRIDES["nu"] = args.nu
    if args.evade_burn is not None:
        OVERRIDES["evade_burn_s"] = args.evade_burn
    if args.reach is not None:
        OVERRIDES["reach"] = args.reach
    if args.wall_growth is not None:
        OVERRIDES["wall_growth"] = args.wall_growth
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "evaluate.log", "w", buffering=1)
    results = {}
    total = len(args.scenarios) * len(args.filters) * args.episodes
    bar = tqdm(total=total, desc="episodes", unit="ep", file=log, mininterval=2)
    t0 = time.time()
    for sc in args.scenarios:
        results[sc] = {}
        for fn in args.filters:
            rows = []
            for ep in range(args.episodes):
                rows.append(run_episode(sc, fn, 10_000 + ep, args.seconds))
                bar.update()
            results[sc][fn] = summarize(rows)
            if args.save_episodes:
                results[sc][fn]["per_episode"] = {
                    "proximity_entries": [r["d_min_entries"] for r in rows],
                    "aware_entries": [r["aware_entries"] for r in rows],
                    "fast_contacts": [sum(1 for v in r["contact_speeds"] if v >= 0.10) for r in rows],
                    "denied_pct": [round(100 * r["denied_frac"], 3) for r in rows],
                    "coverage_pct": [round(100 * r["coverage"], 3) for r in rows]}
            r = results[sc][fn]
            msg = (f"{sc:12s} {fn:6s} entries/ep {r['entries_per_ep']:.3f} aware/ep {r['aware_entries_per_ep']:.3f} "
                   f"(eps {r['episodes_with_entry']:.0%}; "
                   f"certified {r['after_certified_burn']}, best-effort {r['after_best_effort_burn']}, "
                   f"coast-only {r['coast_only_entries']}, unfiltered-thrust {r['unfiltered_after_thrust']}) "
                   f"contacts/ep {r['contacts_per_ep']:.3f} closest {r['closest_m']:.3f} m "
                   f"denied {r['thrust_denied']:.0%} coverage {r['coverage']:.1%} odd/ep {r['odd_exits_per_ep']:.2f} "
                   f"no-safe {r['no_safe_action']:.0f}")
            print(msg, file=log, flush=True)
            print(msg, flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=2))
    bar.close()
    print(f"done in {(time.time() - t0) / 60:.1f} min", file=log)


if __name__ == "__main__":
    main()
