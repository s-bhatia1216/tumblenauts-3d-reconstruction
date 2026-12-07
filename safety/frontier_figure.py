"""Safety vs mobility frontier: one point per filter (+-1 SE), dense and adversarial.

Usage:
    python safety/frontier_figure.py safety/out_v2/results.json [out.png]
"""
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

F = {"none": "none", "coast": "A", "reach": "B", "fleet": "F", "fleet_strict": "F strict",
     "priority": "P", "evade": "E", "coast_strict": "A strict", "reach_strict": "B strict"}
C = {"none": "#4878a8", "coast": "#f58518", "reach": "#54a24b", "fleet": "#e45756",
     "fleet_strict": "#b279a2", "priority": "#9d755d", "evade": "#d62728",
     "coast_strict": "#f2a35c", "reach_strict": "#86b875"}


def se(r, key):
    pe = r.get("per_episode", {}).get(key)
    if not pe:
        return 0.0
    a = np.asarray(pe, float)
    return float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def main(path, out=None):
    res = json.loads(Path(path).read_text())
    out = out or str(Path(path).with_name("frontier.png"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, sc in zip(axes, ("dense", "adversarial")):
        for f, lab in F.items():
            if f not in res.get(sc, {}):
                continue
            r = res[sc][f]
            x, y = 100 * r["thrust_denied"], r["entries_per_ep"]
            ax.errorbar(x, y, xerr=se(r, "denied_pct"), yerr=se(r, "proximity_entries"),
                        fmt="s" if f.endswith("strict") else "o", ms=8, color=C[f], zorder=3,
                        mec="white", ecolor=C[f], elinewidth=1, capsize=2)
            dx, dy = (6, 0.0) if f != "coast_strict" else (-28, 0.02)
            ax.annotate(lab, (x, y), xytext=(x + dx, y + dy), fontsize=10,
                        weight="bold" if f == "evade" else "normal", color=C[f])
        ax.set_xlabel("thrust refused (%)")
        ax.set_title(sc, loc="left", weight="bold")
        ax.grid(color="#e5e7eb")
        ax.set_axisbelow(True)
        ax.set_xlim(-5, 105)
        if sc == "adversarial":
            ax.set_yscale("log")
            ax.set_yticks([0.3, 0.5, 1, 2, 4, 8])
            ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("proximity entries per episode")
    n = next(iter(next(iter(res.values())).values()))["episodes"]
    fig.suptitle(f"Safety against mobility, {n} episodes x 180 s (lower-left is better)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
