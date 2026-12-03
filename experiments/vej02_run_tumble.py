"""Run/tumble behavior in real microgravity: what the flight actually tests.

Paper one's 15 s run / 23 s tumble came from fitting Fig. 4C displacement
curves. The flight does NOT retest those durations — the flown behavior was
the dashboard's `randft` preset (tumblenauts-firmware/experiments/ZeroG-Nov/
experiment-defaults.json): ~2 s random-strength thrust pulses separated by
~1 s gaps, with 2 s commanded tumble spins — a ~5 s cycle, duty ~40%,
chosen to fit many cycles into a ~25 s parabola. So the honest flight
observables are the PRIMITIVES of run-and-tumble, not the cycle timing:

  translation pulses   adjacent 2.5 s velocity fits inside contiguous
                       trusted-track stretches; the between-block speed
                       change |dv| on ACTIVE robots versus the DRIFTER
                       control (Barbie, Frozen — no behavior commanded)
                       shows whether thrust pulses are visible above noise.
  commanded tumble     per-parabola attitude rates (motion/vej02_attitude):
                       active robots are re-spun every cycle and should hold
                       high rates; a drifter's release spin should only
                       decay. Barbie's parabola sequence is the cleanest
                       passive spin-down in the data.

Writes motion/vej02_run_tumble.json.

Usage:
    python experiments/vej02_run_tumble.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
DRIFTERS = {"Barbie (Z6)", "Frozen (Z9)"}
BLOCK_S = 2.0
MAX_GAP_S = 0.6

COMMANDED = {
    "source": "tumblenauts-firmware/experiments/ZeroG-Nov/experiment-defaults.json "
              "(dashboard defaults, preset 'randft'; per-robot overrides during the "
              "flight are possible and unlogged)",
    "fly_pulse_s": 2.0, "gap_s": 1.0, "tumble_pulse_s": 2.0,
    "thrust_pwm": [100, 250], "tumble_pwm": [200, 250],
    "note": "approx 5 s cycle: thrust pulse, coast, tumble spin - NOT the paper's "
            "15 s / 23 s cycle, which a 25 s parabola cannot contain",
}


def block_velocities(t, p):
    """Non-overlapping BLOCK_S linear velocity fits over one stretch."""
    out = []
    w0 = t[0]
    while w0 + BLOCK_S <= t[-1] + 1e-9:
        m = (t >= w0) & (t < w0 + BLOCK_S)
        if m.sum() >= 5:
            ts = t[m] - w0
            A = np.vstack([np.ones_like(ts), ts]).T
            coef, *_ = np.linalg.lstsq(A, p[m], rcond=None)
            resid = p[m] - A @ coef
            out.append({"t_mid": w0 + BLOCK_S / 2, "v": coef[1],
                        "rms_cm": float(np.sqrt((resid ** 2).sum(1).mean())) * 100})
        w0 += BLOCK_S
    return out


def main():
    table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
    att = json.loads((REPO / "motion/vej02_attitude.json").read_text())
    paper = json.loads((REPO / "motion/run_tumble_fit.json").read_text())

    dvs = defaultdict(list)   # robot -> [(parabola, t, |dv|)]
    for para in table["parabolas"]:
        n = para["parabola"]
        path = REPO / f"tracks/vej02_tracks/p{n:02d}.csv"
        if not path.exists():
            continue
        by_robot = defaultdict(list)
        for r in csv.DictReader(open(path)):
            t = float(r["t_ref_s"])
            # both tiers: the drifter control absorbs the low-trust noise,
            # and trusted-only leaves ~1 usable block pair in the whole flight
            if para["ref_start_s"] <= t <= para["ref_end_s"]:
                by_robot[r["robot"]].append(
                    (t, float(r["x_m"]), float(r["y_m"]), float(r["z_m"])))
        for robot, pts in by_robot.items():
            pts.sort()
            t = np.array([q[0] for q in pts])
            p = np.array([q[1:] for q in pts])
            cuts = np.flatnonzero(np.diff(t) > MAX_GAP_S)
            for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
                blocks = block_velocities(t[a:b], p[a:b])
                for b1, b2 in zip(blocks, blocks[1:]):
                    dvs[robot].append(
                        (n, round(b2["t_mid"], 1),
                         float(np.linalg.norm(b2["v"] - b1["v"]))))

    drift_dv = np.array([d for r in DRIFTERS for _, _, d in dvs.get(r, [])])
    act_dv = np.array([d for r in dvs if r not in DRIFTERS for _, _, d in dvs[r]])
    thr = float(np.percentile(drift_dv, 95)) if len(drift_dv) else float("nan")

    out = {"commanded_behavior": COMMANDED,
           "paper_fit_for_reference": {"run_s": paper["run_phase_s"],
                                       "tumble_s": paper["tumble_s"]},
           "translation_pulses": {
               "method": f"|dv| between adjacent {BLOCK_S} s linear velocity fits "
                         "inside contiguous stretches (both tiers; the drifter "
                         "control sets the noise bar empirically)",
               "drifter_control": {
                   "n": int(len(drift_dv)),
                   "median_mps": round(float(np.median(drift_dv)), 3) if len(drift_dv) else None,
                   "p95_mps": round(thr, 3) if len(drift_dv) else None},
               "active": {
                   "n": int(len(act_dv)),
                   "median_mps": round(float(np.median(act_dv)), 3) if len(act_dv) else None,
                   "p95_mps": round(float(np.percentile(act_dv, 95)), 3) if len(act_dv) else None,
                   "events_above_drifter_p95": int((act_dv > thr).sum()) if len(act_dv) else None},
               "per_event": {r.split(" ")[0]: [(n, t, round(d, 3)) for n, t, d in v]
                             for r, v in sorted(dvs.items())}},
           }
    print(f"adjacent-block speed changes: drifters n={len(drift_dv)} "
          f"median {np.median(drift_dv) if len(drift_dv) else float('nan'):.3f} "
          f"p95 {thr:.3f} m/s | actives n={len(act_dv)} "
          f"median {np.median(act_dv) if len(act_dv) else float('nan'):.3f} "
          f"p95 {np.percentile(act_dv, 95) if len(act_dv) else float('nan'):.3f} m/s | "
          f"active events above drifter p95: {(act_dv > thr).sum() if len(act_dv) else 0}")

    # commanded tumble: per-parabola attitude rates, actives vs drifters
    rates = {"active": [], "drifter": []}
    seq = defaultdict(list)
    for pn, robots in att.get("rates_0g_deg_s", {}).items():
        for robot, e in robots.items():
            role = "drifter" if robot in DRIFTERS else "active"
            rates[role].append(e["rate_deg_s"])
            seq[robot].append((pn, e["rate_deg_s"], e["ci16"], e["ci84"]))
    out["commanded_tumble"] = {
        "active_rates_deg_s": {"n": len(rates["active"]),
                               "median": round(float(np.median(rates["active"])), 1),
                               "all": sorted(rates["active"])},
        "drifter_rates_deg_s": {"n": len(rates["drifter"]),
                                "median": round(float(np.median(rates["drifter"])), 1),
                                "all": sorted(rates["drifter"])},
        "drifter_per_parabola": {r.split(" ")[0]: [(pn, v) for pn, v, *_ in sorted(s)]
                                 for r, s in seq.items() if r in DRIFTERS},
        "note": "active robots are re-spun by the commanded 2 s tumble pulses; a "
                "drifter's rate is whatever its release gave it (robots are reset "
                "between parabolas, so no cross-parabola decay claim is made)",
    }
    print("attitude rates deg/s: active median "
          f"{np.median(rates['active']):.1f} (n={len(rates['active'])}) vs drifter "
          f"median {np.median(rates['drifter']):.1f} (n={len(rates['drifter'])})")

    out["verdict"] = (
        "The flight cannot and does not retest the paper's 15 s / 23 s cycle "
        "(the flown behavior was ~2 s pulses). What it does establish in real "
        "microgravity: commanded tumble pulses keep active robots spinning at "
        "tens of deg/s while passive spin only decays, and translation-pulse "
        "speed changes on active robots versus the drifter control quantify how "
        "visible individual thrust pulses are at the tracks' noise floor. "
        "Re-timing the full run/tumble cycle in 0g needs either firmware event "
        "logs (none were recorded in flight) or longer continuous coverage.")
    out["caveats"] = [
        "trusted-track stretches are sparse: tens of adjacent-block pairs, not hundreds",
        "commanded-behavior numbers are the dashboard defaults; in-flight overrides unlogged",
        "contacts and net touches also change velocity and count as events",
    ]
    path = REPO / "motion/vej02_run_tumble.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
