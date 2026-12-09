"""Safety vs mobility frontier: one point per filter (+-1 SE), dense and adversarial.

Usage:
    python safety/frontier_figure.py safety/out_v2/results.json [out.png]
    python safety/frontier_figure.py RESULTS [RESULTS ...] --out out.png --title "..."

Several results files are merged (later files add or override (scenario,
filter) cells), e.g. the sound-branch runs of safety/out_1d_ball plus the
E-HJ runs of safety/out_1f while the full re-sweep (safety/out_sound) runs.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

F = {"none": "none", "coast": "A", "reach": "B", "fleet": "F", "fleet_strict": "F strict",
     "priority": "P", "evade": "E v2", "coast_strict": "A strict", "reach_strict": "B strict", "evade_hj": "E-HJ"}
C = {"none": "#4878a8", "coast": "#f58518", "reach": "#54a24b", "fleet": "#e45756",
     "fleet_strict": "#b279a2", "priority": "#9d755d", "evade": "#d62728",
     "coast_strict": "#f2a35c", "reach_strict": "#86b875", "evade_hj": "#7b3294"}


def se(r, key):
    pe = r.get("per_episode", {}).get(key)
    if not pe:
        return 0.0
    a = np.asarray(pe, float)
    return float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else 0.0


def merge(paths):
    res = {}
    for p in paths:
        for sc, d in json.loads(Path(p).read_text()).items():
            res.setdefault(sc, {}).update(d)
    return res


def main(paths, out=None, title=None, logy_adv=True):
    res = merge(paths)
    out = out or str(Path(paths[0]).with_name("frontier.png"))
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
            if f == "evade_hj":
                dx, dy = (-27, 0.012 if sc == "dense" else 0.0)
            ax.annotate(lab, (x, y), xytext=(x + dx, y + dy), fontsize=10,
                        weight="bold" if f == "evade" else "normal", color=C[f])
        ax.set_xlabel("thrust refused (%)")
        ax.set_title(sc, loc="left", weight="bold")
        ax.grid(color="#e5e7eb")
        ax.set_axisbelow(True)
        ax.set_xlim(-5, 105)
        if sc == "adversarial" and logy_adv:
            ax.set_yscale("log")
            ax.set_yticks([0.3, 0.5, 1, 2, 4, 8])
            ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.get_yaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_ylabel("proximity entries per episode")
    n = next(iter(next(iter(res.values())).values()))["episodes"]
    fig.suptitle(title or f"Safety against mobility, {n} episodes x 180 s (lower-left is better)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None)
    a = ap.parse_args()
    # backwards compatible: `results.json out.png`
    if a.out is None and len(a.results) == 2 and a.results[1].endswith(".png"):
        main([a.results[0]], a.results[1], a.title)
    else:
        main(a.results, a.out, a.title)
