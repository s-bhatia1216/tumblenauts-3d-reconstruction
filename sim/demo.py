"""Baseline runs of the simulator with no safety filter.

Usage:
    python sim/demo.py --episodes 20 --seconds 120
Prints failure-set entries per episode for both regimes and saves one plotted
episode per regime to sim/out/.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tumblesim import Config, Simulator  # noqa: E402

BLIND = "motion/blind_spots_2026-09-29.json"
ERR = "tracks/error_model.json"


def plot(log, cfg, path, title):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for i in range(cfg.n_robots):
        ax[0].plot(log["p"][:, i, 0], log["p"][:, i, 1], lw=0.8, label=f"robot {i}")
    ax[0].set_xlim(0, cfg.arena_m[0]); ax[0].set_ylim(0, cfg.arena_m[1]); ax[0].set_aspect("equal")
    ax[0].set_title("top view (m)"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(log["t"], log["min_dist"], lw=0.8)
    ax[1].axhline(cfg.d_min_m, color="r", lw=1, ls="--", label="d_min")
    ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("closest pair distance (m)"); ax[1].legend(frameon=False)
    ax[2].plot(log["t"], log["since_seen"].max(1), lw=0.8)
    ax[2].set_xlabel("time (s)"); ax[2].set_ylabel("longest time since seen (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=120)
    args = ap.parse_args()
    out = Path("sim/out")
    out.mkdir(parents=True, exist_ok=True)
    for regime in ("microgravity", "arena"):
        rows = []
        for ep in tqdm(range(args.episodes), desc=f"{regime:12s}", unit="ep"):
            cfg = Config(regime=regime, blind_spots_json=BLIND, error_model_json=ERR, seed=ep)
            sim = Simulator(cfg)
            log = sim.run(args.seconds, log_every=6)
            rows.append(sim.summary() | {"closest_m": float(log["min_dist"].min()),
                                         "max_speed": float(np.linalg.norm(log["v"], axis=2).max())})
            if ep == 0:
                plot(log, cfg, out / f"baseline_{regime}.png", f"{regime}, no filter, seed 0")
        d = np.array([r["d_min_entries"] for r in rows]); c = np.array([r["contacts"] for r in rows])
        print(f"{regime:12s} {args.episodes} x {args.seconds:.0f}s: d_min entries/episode {d.mean():.1f} "
              f"(episodes with any: {(d > 0).mean():.0%}), contacts/episode {c.mean():.1f}, "
              f"max speed {max(r['max_speed'] for r in rows):.2f} m/s")


if __name__ == "__main__":
    main()
