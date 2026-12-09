"""Compare two Monte Carlo result files (evaluate.py / sweep.py layout) filter by filter.

Prints, per scenario, one row per filter with the headline metrics from the
reference run and the new run side by side, and paired-seed Wilcoxon tests on
proximity entries for the pairs of filters named with --test (needs the
per_episode arrays, i.e. runs made with --save-episodes).

Usage:
    python safety/compare_results.py safety/out_midterm/results.json safety/out_v2/results.json
    python safety/compare_results.py ref.json new.json --test evade priority --test evade coast
"""
import argparse
import json
from pathlib import Path

import numpy as np

ORDER = ["none", "coast", "coast_strict", "reach", "reach_strict", "fleet", "fleet_strict", "priority", "evade", "evade_hj"]
LABEL = {"none": "no filter", "coast": "A coast", "coast_strict": "A strict", "reach": "B reach",
         "reach_strict": "B strict", "fleet": "F fleet", "fleet_strict": "F strict", "priority": "P priority",
         "evade": "E evade", "evade_hj": "E-HJ"}


def fast(r):
    s = r.get("contact_speed_m_s", {})
    if not s.get("n"):
        return 0.0
    return s["n"] * (1 - s.get("below_10cm_s", 1.0)) / r["episodes"]


def cell(r):
    if r is None:
        return f"{'-':>7} {'-':>6} {'-':>6} {'-':>5} {'-':>5}"
    return (f"{r['entries_per_ep']:7.2f} {r['contacts_per_ep']:6.2f} {fast(r):6.2f} "
            f"{100 * r['thrust_denied']:5.0f} {100 * r['coverage']:5.1f}")


def wilcoxon(a, b):
    try:
        from scipy.stats import wilcoxon as w
    except ImportError:
        return None
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == b):
        return 1.0
    return float(w(a, b, zero_method="wilcox").pvalue)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("new")
    ap.add_argument("--test", nargs=2, action="append", default=[], metavar=("F1", "F2"))
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    ref = json.loads(Path(args.ref).read_text())
    new = json.loads(Path(args.new).read_text())
    hdr = "entries contact  fast deny%  cov%"
    for sc in new:
        print(f"\n{sc}")
        print(f"{'filter':12s} | {'reference: ' + hdr:>38s} | {'new: ' + hdr:>38s}")
        for fn in ORDER:
            r0, r1 = ref.get(sc, {}).get(fn), new[sc].get(fn)
            if r0 is None and r1 is None:
                continue
            print(f"{LABEL[fn]:12s} | {cell(r0):>38s} | {cell(r1):>38s}")
        for f1, f2 in args.test:
            a = new[sc].get(f1, {}).get("per_episode", {}).get("proximity_entries")
            b = new[sc].get(f2, {}).get("per_episode", {}).get("proximity_entries")
            if a and b:
                p = wilcoxon(a, b)
                diff = sum(x != y for x, y in zip(a, b))
                print(f"  {LABEL[f1]} vs {LABEL[f2]}: proximity entries {np.mean(a):.2f} vs {np.mean(b):.2f}, "
                      f"{diff} of {len(a)} seed pairs differ, Wilcoxon p = {p if p is None else round(p, 3)}")
    print("\nentries = proximity entries / episode, contact = physical contacts / episode, "
          "fast = contacts >= 10 cm/s / episode, deny% = thrust requests refused, cov% = 20 cm voxels visited")
    if args.markdown:
        for sc in new:
            print(f"\n| {sc} | " + " | ".join(LABEL[f] for f in ORDER if f in new[sc]) + " |")
            print("|---|" + "---|" * len([f for f in ORDER if f in new[sc]]))
            for key, name in (("entries_per_ep", "entries/ep"), ("thrust_denied", "denied"), ("coverage", "coverage")):
                vals = []
                for f in ORDER:
                    if f in new[sc]:
                        v = new[sc][f][key]
                        vals.append(f"{v:.2f}" if key == "entries_per_ep" else f"{100 * v:.0f} %")
                print(f"| {name} | " + " | ".join(vals) + " |")


if __name__ == "__main__":
    main()
