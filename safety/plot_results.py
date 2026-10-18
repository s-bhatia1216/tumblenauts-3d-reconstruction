"""Plot the Monte Carlo results: failure-set entries by cause, and the cost of safety.

Usage:
    python safety/plot_results.py safety/out/results.json
Writes safety/out/results.png and prints a markdown table.
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FILTERS = [("none", "no filter"), ("coast", "A: coast barrier"), ("reach", "B: reachability")]


def main(path):
    res = json.loads(Path(path).read_text())
    scen = list(res)
    x = np.arange(len(scen))
    w = 0.27
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    colors = ["#888888", "#2a6fb0", "#d0762a"]
    for k, (f, label) in enumerate(FILTERS):
        ep = np.array([res[s][f]["episodes"] for s in scen], float)
        cert = np.array([res[s][f]["after_certified_burn"] for s in scen]) / ep
        best = np.array([res[s][f]["after_best_effort_burn"] for s in scen]) / ep
        coast = np.array([res[s][f]["coast_only_entries"] for s in scen]) / ep
        unf = np.array([res[s][f]["unfiltered_after_thrust"] for s in scen]) / ep
        pos = x + (k - 1) * w
        ax[0].bar(pos, unf + cert, w, color=colors[k], label=label)
        ax[0].bar(pos, best, w, bottom=unf + cert, color=colors[k], alpha=0.5, hatch="//")
        ax[0].bar(pos, coast, w, bottom=unf + cert + best, color=colors[k], alpha=0.25)
        ax[1].bar(pos, [res[s][f]["coverage"] * 100 for s in scen], w, color=colors[k], label=label)
        ax[2].bar(pos, [res[s][f]["thrust_denied"] * 100 for s in scen], w, color=colors[k], label=label)
    ax[0].set_ylabel("failure-set entries per 3-min episode")
    ax[0].set_title("entries (solid: after thrust, hatched: best-effort, light: coasting)")
    ax[1].set_ylabel("inspection coverage (% of 20 cm voxels)")
    ax[1].set_title("performance")
    ax[2].set_ylabel("thrust requests refused (%)")
    ax[2].set_title("cost of safety")
    for a in ax:
        a.set_xticks(x, scen, rotation=30, ha="right")
        a.spines[["top", "right"]].set_visible(False)
    ax[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = Path(path).with_name("results.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}\n")
    print("| scenario | filter | entries / ep | after certified burn | best-effort | coasting | contacts / ep "
          "| closest (m) | coverage | thrust refused | ODD exits / ep |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in scen:
        for f, label in FILTERS:
            r = res[s][f]
            print(f"| {s} | {label} | {r['entries_per_ep']:.2f} | "
                  f"{r['after_certified_burn'] if f != 'none' else '-'} | "
                  f"{r['after_best_effort_burn'] if f != 'none' else '-'} | {r['coast_only_entries']} | "
                  f"{r['contacts_per_ep']:.2f} | {r['closest_m']:.3f} | {r['coverage']:.1%} | "
                  f"{r['thrust_denied']:.0%} | {r['odd_exits_per_ep']:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "safety/out/results.json")
