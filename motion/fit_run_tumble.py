"""Fit run and tumble durations to the Tumblenauts paper's simulator results.

Ramshanker et al. (ANTS 2026), Fig. 4C: mean displacement from the origin after
100 s for run resistance r = 0.9, 0.5, 0.1 is 207 +/- 12, 1012 +/- 26 and
1444 +/- 93 cm. Their model (Algorithm 1): each step is a tumble to a uniformly
random heading, then a run phase in which the thruster fires with probability
1 - r; the robot moves at v = 82 cm/s while firing and is stationary otherwise.

The paper does not give the step durations, so this fits a tumble duration
T_t and a run-phase duration T_r (fixed per step) that reproduce the three
reported displacements.

Usage:
    python motion/fit_run_tumble.py --out motion/run_tumble_fit.json
"""

import argparse
import json
from pathlib import Path

import numpy as np

V = 0.82
TARGETS = {0.9: (2.07, 0.12), 0.5: (10.12, 0.26), 0.1: (14.44, 0.93)}  # metres
DURATION = 100.0


def mean_displacement(r, t_tumble, t_run, n_agents=4000, seed=0):
    rng = np.random.default_rng(seed)
    period = t_tumble + t_run
    n_steps = int(np.ceil(DURATION / period))
    pos = np.zeros((n_agents, 3))
    t = 0.0
    for _ in range(n_steps):
        t += t_tumble
        if t >= DURATION:
            break
        run = min(t_run, DURATION - t)
        h = rng.normal(size=(n_agents, 3))
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        fire = rng.random(n_agents) > r
        pos += h * (V * run * fire)[:, None]
        t += t_run
    return float(np.mean(np.linalg.norm(pos, axis=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="motion/run_tumble_fit.json")
    args = ap.parse_args()
    best = None
    grid_t = np.round(np.r_[np.arange(0.25, 5, 0.25), np.arange(5, 40.1, 1.0)], 2)
    grid_r = np.round(np.r_[np.arange(0.25, 5, 0.25), np.arange(5, 40.1, 1.0)], 2)
    for tt in grid_t:
        for tr in grid_r:
            pred = {r: mean_displacement(r, tt, tr, n_agents=800) for r in TARGETS}
            cost = sum(((pred[r] - m) / s) ** 2 for r, (m, s) in TARGETS.items())
            if best is None or cost < best[0]:
                best = (cost, tt, tr, pred)
    cost, tt, tr, _ = best
    pred = {r: mean_displacement(r, tt, tr) for r in TARGETS}  # re-evaluate with more agents
    print(f"best fit: tumble {tt:.2f} s, run phase {tr:.2f} s (chi2 {cost:.1f})")
    for r, (m, s) in TARGETS.items():
        print(f"   r = {r}: model {pred[r] * 100:6.0f} cm   paper {m * 100:6.0f} +/- {s * 100:.0f} cm")
    Path(args.out).write_text(json.dumps({
        "source": "fit to Ramshanker et al. ANTS 2026 Fig. 4C (100 s mean displacement vs run resistance)",
        "assumptions": "fixed tumble and run-phase durations per step; v = 0.82 m/s while firing, stationary otherwise",
        "tumble_s": tt, "run_phase_s": tr, "chi2": cost,
        "check_cm": {str(r): {"model": pred[r] * 100, "paper": TARGETS[r][0] * 100} for r in TARGETS}}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
