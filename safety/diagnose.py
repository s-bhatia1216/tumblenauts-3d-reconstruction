"""Root-cause failure-set entries that follow a certified burn (counterexamples).

Replays a scenario with a filter, and for every entry attributed to a certified
burn checks, over the window from that burn to the entry:
  - whether either robot's position estimate error exceeded its assumed
    radius (camera-tier e_pair / 2 plus growth while unseen),
  - whether either robot's velocity estimate error exceeded nu,
  - whether either robot hit the net or another robot in between (cascades),
  - whether a later tumble re-aimed either robot.

Usage:
    python safety/diagnose.py --scenario adversarial --filter coast --episodes 50 [--wall-growth full] [--reach segment]

The --wall-growth / --reach flags select the reachable-set variant exactly as
evaluate.py does, so the episodes replayed here are the sweep's own.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "safety"))
import evaluate as ev  # noqa: E402
from tumblesim import Config, Simulator  # noqa: E402
from common import robot_uncertainty  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="adversarial")
    ap.add_argument("--filter", default="coast")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--wall-growth", choices=["full", "restitution"], default=None)
    ap.add_argument("--reach", choices=["ball", "segment"], default=None)
    args = ap.parse_args()
    if args.wall_growth is not None:
        ev.OVERRIDES["wall_growth"] = args.wall_growth
    if args.reach is not None:
        ev.OVERRIDES["reach"] = args.reach
    causes = []
    for ep in range(args.episodes):
        cfg = Config(blind_spots_json=ev.BLIND, error_model_json=ev.ERR, seed=10_000 + ep, **ev.SCENARIOS[args.scenario])
        filt = ev.make_filter(args.filter, cfg)
        trace = []

        def policy(sim, s, filt=filt, trace=trace):
            out = filt(sim, s)
            if abs(s.t - round(s.t / 0.1) * 0.1) < cfg.dt / 2:  # 10 Hz trace
                ests = [filt.vel.velocity(i) for i in range(cfg.n_robots)]
                rho = [robot_uncertainty(filt.b, s.tier[i], s.since_seen[i], np.linalg.norm(ests[i][0]))
                       for i in range(cfg.n_robots)]
                trace.append((s.t, s.p.copy(), s.v.copy(), s.p_hat.copy(), s.since_seen.copy(),
                              np.array([e[0] for e in ests]), np.array(rho), s.mode.copy()))
            return out

        sim = Simulator(cfg, policy=policy)
        sim.run(args.seconds, log_every=10 ** 9)
        for e in [e for e in sim.events if e[1] == "near"]:
            t_e, pair = e[0], e[2]
            if filt.attribute(t_e, pair, filt.b.horizon) != "certified":
                continue
            t_b = max(t for (t, r, k) in filt.burns if r in pair and k == "certified" and 0 <= t_e - t <= filt.b.horizon)
            win = [x for x in trace if t_b - 1e-6 <= x[0] <= t_e]
            pos_exceed = any(np.linalg.norm(x[1][r] + x[2][r] * x[4][r] - x[3][r] - x[5][r] * x[4][r]) > x[6][r]
                             for x in win for r in pair)
            vel_exceed = any(np.linalg.norm(x[5][r] - x[2][r]) > filt.b.nu for x in win for r in pair)
            hits = [ev_ for ev_ in sim.events if t_b <= ev_[0] < t_e and ev_[1] in ("wall", "contact")
                    and ((ev_[1] == "wall" and ev_[2] in pair) or (ev_[1] == "contact" and set(ev_[2]) & set(pair)))]
            third = any(ev_[1] == "contact" and not set(ev_[2]) <= set(pair) for ev_ in hits)
            retumble = any(x[7][r] == 1 for x in win for r in pair)
            causes.append({"episode": ep, "t_burn": round(t_b, 2), "t_entry": round(t_e, 2), "pair": pair,
                           "position_bound_exceeded": pos_exceed, "velocity_bound_exceeded": vel_exceed,
                           "net_bounces": sum(1 for h in hits if h[1] == "wall"),
                           "contact_with_third_robot": third, "tumbled_in_between": retumble})
    print(f"{args.scenario} / {args.filter} (wall_growth={ev.OVERRIDES.get('wall_growth', 'full')}, "
          f"reach={ev.OVERRIDES.get('reach', 'ball')}): {len(causes)} entries after a certified burn")
    for c in causes:
        print("  ", c)


if __name__ == "__main__":
    main()
