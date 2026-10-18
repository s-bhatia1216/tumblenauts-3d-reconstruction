"""Measure the velocity-estimate error bound nu and the speed bound v_max in simulation.

Runs the simulator with the measured sensor model and no filter, at the most
demanding thrust (paper max 14 mN) and lowest run resistance, and compares the
filters' velocity estimator with the true velocity at every control step.

Usage:
    python safety/calibrate_nu.py --episodes 20 --seconds 180
Writes safety/nu_calibration.json (nu = 99th percentile per-robot error).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "safety"))
from tumblesim import Config, Simulator  # noqa: E402
from common import VelocityEstimator  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--method", choices=["theil", "ols"], default="theil")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    errs, speeds, near = [], [], []
    for ep in tqdm(range(args.episodes), desc="nu calibration", unit="ep"):
        cfg = Config(regime="microgravity", n_robots=3, thrust_n=0.014, run_resistance=0.1,
                     blind_spots_json="motion/blind_spots_2026-09-29.json",
                     error_model_json="tracks/error_model.json", seed=1000 + ep)
        est = VelocityEstimator(cfg.n_robots, window=args.window, method=args.method)
        state = {"next": 0.0}

        def policy(sim, s):
            est.update(s.t, s.p_hat, s.since_seen == 0)
            if s.t >= state["next"]:
                state["next"] = s.t + 0.1
                last_wall = {e[2]: e[0] for e in sim.events if e[1] == "wall"}
                box = np.array(cfg.arena_m)
                for i in range(cfg.n_robots):
                    v, ok = est.velocity(i)
                    if ok:
                        # "near wall": the estimate is within 0.2 m of the net or a bounce was < 1 s ago
                        gap = np.min(np.minimum(s.p_hat[i], box - s.p_hat[i]))
                        nw = gap < 0.2 + cfg.radius_m or s.t - last_wall.get(i, -1e9) < 1.0
                        errs.append(float(np.linalg.norm(v - s.v[i])))
                        near.append(nw)
                    speeds.append(float(np.linalg.norm(s.v[i])))
            return {}

        Simulator(cfg, policy=policy).run(args.seconds, log_every=10 ** 9)
    errs, speeds, near = np.array(errs), np.array(speeds), np.array(near)
    q = lambda x: {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)),  # noqa: E731
                   "p99": float(np.percentile(x, 99)), "n": int(len(x))}
    out = {"velocity_error_m_s": {"all": q(errs), "away_from_net": q(errs[~near]), "near_net": q(errs[near])},
           "speed_m_s": {"p99": float(np.percentile(speeds, 99)), "max": float(speeds.max())},
           "nu": float(np.percentile(errs[~near], 99)), "v_max": float(speeds.max()),
           "rule": "filters use nu away from the net and v_max within 0.2 m of it (bounce direction unknown)",
           "estimator": {"window_s": args.window, "method": args.method},
           "conditions": "microgravity, 3 robots, 14 mN thrust, r = 0.1, measured blind spots and camera errors"}
    if not args.no_write:
        Path("safety/nu_calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
