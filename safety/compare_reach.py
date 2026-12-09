"""Paired comparison of reachable-set variants on the same seeds.

Reads the sweep outputs of safety/sweep.py for several variants and prints, per
scenario and filter, proximity entries / episode, thrust refused, coverage and
contacts, plus seed-paired Wilcoxon tests between a chosen pair of variants
(needs the per_episode arrays, i.e. runs made with --save-episodes, which
sweep.py always does).

Usage:
    python safety/compare_reach.py --variants out_v2=safety/out_v2/results.json \
        ball=safety/out_1d_ball/results.json segment=safety/out_1d_segment/results.json \
        --test segment ball --test ball out_v2 --filters coast coast_strict priority evade \
        --scenarios dense adversarial flight [--markdown]
"""
import argparse
import json
from pathlib import Path

import numpy as np

LABEL = {"none": "no filter", "coast": "A coast", "coast_strict": "A strict", "reach": "B reach",
         "reach_strict": "B strict", "fleet": "F fleet", "fleet_strict": "F strict", "priority": "P priority",
         "evade": "E v2", "evade_hj": "E-HJ"}


def wilcoxon(a, b):
    from scipy.stats import wilcoxon as w
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.all(a == b):
        return 1.0, 0
    return float(w(a, b, zero_method="wilcox").pvalue), int((a != b).sum())


def se(r, key):
    pe = r.get("per_episode", {}).get(key)
    if not pe:
        return float("nan")
    a = np.asarray(pe, float)
    return float(a.std(ddof=1) / np.sqrt(len(a)))


def fast(r):
    s = r.get("contact_speed_m_s", {})
    if not s.get("n"):
        return 0.0
    return s["n"] * (1 - s.get("below_10cm_s", 1.0)) / r["episodes"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--test", nargs=2, action="append", default=[], metavar=("V1", "V2"))
    ap.add_argument("--filters", nargs="*", default=["coast", "coast_strict", "priority", "evade"])
    ap.add_argument("--scenarios", nargs="*", default=["dense", "adversarial", "flight"])
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    V = {}
    for spec in args.variants:
        name, path = spec.split("=", 1)
        V[name] = json.loads(Path(path).read_text())
    names = list(V)
    for sc in args.scenarios:
        print(f"\n== {sc}")
        hdr = f"{'filter':12s} | " + " | ".join(f"{n + ': entries  deny%   cov% contacts':>40s}" for n in names)
        print(hdr)
        for fn in args.filters:
            cells = []
            for n in names:
                r = V[n].get(sc, {}).get(fn)
                if r is None:
                    cells.append(f"{'-':>40s}")
                    continue
                cells.append(f"{r['entries_per_ep']:6.2f}+-{se(r, 'proximity_entries'):4.2f} {100 * r['thrust_denied']:5.1f}+-{se(r, 'denied_pct'):3.1f} "
                             f"{100 * r['coverage']:5.1f} {r['contacts_per_ep']:6.2f}")
            print(f"{LABEL.get(fn, fn):12s} | " + " | ".join(cells))
        for v1, v2 in args.test:
            for fn in args.filters:
                r1, r2 = V[v1].get(sc, {}).get(fn), V[v2].get(sc, {}).get(fn)
                if not (r1 and r2):
                    continue
                out = [f"  {LABEL.get(fn, fn):10s} {v1} vs {v2}:"]
                for key, lab in (("proximity_entries", "entries"), ("denied_pct", "refused %"), ("coverage_pct", "coverage %")):
                    a = r1["per_episode"].get(key)
                    b = r2["per_episode"].get(key)
                    if a and b:
                        p, nd = wilcoxon(a, b)
                        out.append(f"{lab} {np.mean(a):.2f} vs {np.mean(b):.2f} ({nd} pairs differ, p = {p:.3g})")
                print("  ".join(out))
    if args.markdown:
        for sc in args.scenarios:
            print(f"\n| {sc} | " + " | ".join(f"{n} entries | {n} refused | {n} coverage" for n in names) + " |")
            print("|---|" + "---|" * (3 * len(names)))
            for fn in args.filters:
                row = [LABEL.get(fn, fn)]
                for n in names:
                    r = V[n].get(sc, {}).get(fn)
                    row += ["-", "-", "-"] if r is None else [f"{r['entries_per_ep']:.2f}", f"{100 * r['thrust_denied']:.0f} %",
                                                              f"{100 * r['coverage']:.1f} %"]
                print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
