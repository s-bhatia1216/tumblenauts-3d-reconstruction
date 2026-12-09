"""One table over every six-camera product: coverage, accuracy, speeds.

Reads output/pNN_multicam/{report,validation}.json and poses3d.csv for every
finished parabola and prints two markdown tables (the slide/paper source for
"what the whole flight looks like through six cameras"):

  1. per parabola: robots, 0g window, rows, coverage per robot (% of the 0g
     window with a fix), floor-stereo median / p95 error vs the rod-pair truth,
     leave-one-camera-out median.
  2. per (parabola, robot): peak speed from the smoothed velocity columns
     (stereo tiers only: pnp rows gave 2 to 3 m/s single-tag outliers on p10
     and p13, single-ray / interp rows carry no independent velocity), with
     the tier that carried the peak.

Also writes output/multicam_summary.json with the same numbers.

    python experiments/multicam_summary.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPEED_TIERS = {"stereo_rod", "stereo_mixed", "stereo_polka"}     # pnp peaks above 1 m/s were single-tag outliers (p10, p13)
DRIFTERS = {"Barbie (Z6)", "Frozen (Z9)"}


def short(name):
    return name.split(" ")[0]


def main():
    out = {"parabolas": {}}
    rows1 = [["p", "half", "robots", "0g s", "rows", "coverage % per robot (drifter marked *)", "floor-stereo vs rod truth", "leave-one-out median"]]
    rows2 = [["p", "robot", "peak speed m/s", "at s", "tier", "fixes (speed tiers)"]]
    for n in range(16):
        d = ROOT / f"output/p{n:02d}_multicam"
        if not (d / "report.json").exists():
            continue
        rep = json.loads((d / "report.json").read_text())
        val = json.loads((d / "validation.json").read_text()) if (d / "validation.json").exists() else {}
        robots = rep["robots"]
        cov = {r: v["coverage_0g_pct"] for r, v in robots.items()}
        n_rows = val.get("n_rows") or sum(sum(v["tiers"].values()) for v in robots.values())
        te = val.get("tier_error_vs_rod_truth_m", {}).get("stereo_polka", {})
        loo = val.get("leave_one_camera_out_perp_m", {})
        loo_med = np.median([v["median"] for v in loo.values()]) if loo else None
        win = rep.get("window_s") or rep.get("t1_ref_s", 0) - rep.get("t0_ref_s", 0)
        cov_txt = ", ".join(f"{short(r)}{'*' if r in DRIFTERS else ''} {c:.0f}" for r, c in sorted(cov.items(), key=lambda kv: -kv[1]))
        err_txt = f"{100 * te['median']:.1f} / {100 * te['p95']:.1f} cm (n={te['n']})" if te else "no polka-vs-rod overlap"
        rows1.append([f"p{n:02d}", rep.get("half", ""), str(len(robots)), f"{win:.1f}" if win else "", str(n_rows), cov_txt,
                      err_txt, f"{100 * loo_med:.1f} cm" if loo_med is not None else ""])
        # speeds
        peaks = {}
        by = defaultdict(list)
        with open(d / "poses3d.csv") as fh:
            for r in csv.DictReader(fh):
                if r["tier"] not in SPEED_TIERS:
                    continue
                v = float(np.hypot(np.hypot(float(r["vx_mps"]), float(r["vy_mps"])), float(r["vz_mps"])))
                by[r["robot"]].append((v, float(r["t_ref_s"]), r["tier"]))
        for rob, lst in sorted(by.items()):
            v, t, tier = max(lst)
            peaks[rob] = {"peak_speed_mps": round(v, 3), "t_ref_s": t, "tier": tier, "n_fixes": len(lst)}
            rows2.append([f"p{n:02d}", short(rob) + ("*" if rob in DRIFTERS else ""), f"{v:.2f}", f"{t:.1f}", tier, str(len(lst))])
        out["parabolas"][f"p{n:02d}"] = {"half": rep.get("half"), "window_s": win, "n_rows": n_rows, "coverage_pct": cov,
                                          "floor_stereo_vs_rod_truth_m": te or None,
                                          "leave_one_out_median_m": round(float(loo_med), 4) if loo_med is not None else None,
                                          "peak_speed": peaks}

    def md(rows):
        w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        lines = ["| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(rows[0])) + " |",
                 "|" + "|".join("-" * (x + 2) for x in w) + "|"]
        lines += ["| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |" for r in rows[1:]]
        return "\n".join(lines)

    print(md(rows1))
    print()
    print(md(rows2))
    allp = [(p["peak_speed_mps"], k, r) for k, v in out["parabolas"].items() for r, p in v["peak_speed"].items()]
    allp.sort(reverse=True)
    out["fastest"] = [{"parabola": k, "robot": r, "peak_speed_mps": v} for v, k, r in allp[:5]]
    act = [v for v, k, r in allp if r not in DRIFTERS]
    drf = [v for v, k, r in allp if r in DRIFTERS]
    out["peak_speed_summary"] = {"active_median": round(float(np.median(act)), 3), "active_max": round(max(act), 3),
                                 "drifter_median": round(float(np.median(drf)), 3), "drifter_max": round(max(drf), 3)}
    print()
    print("fastest five:", out["fastest"])
    print("peak speed summary:", out["peak_speed_summary"])
    (ROOT / "output/multicam_summary.json").write_text(json.dumps(out, indent=1))
    print("-> output/multicam_summary.json")


if __name__ == "__main__":
    main()
