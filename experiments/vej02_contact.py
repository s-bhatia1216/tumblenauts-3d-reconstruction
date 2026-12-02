"""The one robot-robot contact captured in flight: an effective-restitution fit.

Parabola 7: Wakanda (Z4) closes on Pembroke (Z3) from 90 cm to 8.9 cm center
distance (robot diameter 9.0 cm) at t=261.3 s, then separates. Pembroke is
NOT free: it sits ~2.5 cm off the -z net the whole time (box z = 0.07 m,
radius 0.045 m) and its net displacement over 261.4-267.0 s is a few cm, so
the collision partner is effectively (robot + net) with near-infinite mass.
Two-body restitution is therefore not identifiable here -- the momentum
deficit between the pre/post fits (~0.5 m/s, absorbed by the net) proves it.

What IS measurable, and what the simulator needs for net-adjacent contacts
(the common case in a 2 m arena), is Wakanda's effective restitution off the
composite: fit Wakanda's ballistic line before and after and compare speeds.

Caveat: post-contact Wakanda has only two fixes (262.0, 263.2 s), a
two-point velocity with ~2 cm/s error against the 0.57 m/s approach.
"""
import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MOVER, PINNED = "Wakanda (Z4)", "Pembroke (Z3)"
PRE = (259.6, 261.35)      # monotonic approach
POST = (261.95, 263.25)    # after separation
PIN_WIN = (261.4, 267.0)   # window used to show Pembroke stays put
NET_N = np.array([0.0, 0.0, 1.0])  # -z face of the box = the net Pembroke sits on


def load(robot):
    pts = {}
    for r in csv.DictReader(open(REPO / "tracks/vej02_tracks/p07.csv")):
        if r.get("tier", "trusted") != "trusted":
            continue
        if r["robot"] == robot:
            pts[round(float(r["t_ref_s"]) * 10)] = np.array(
                [float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
    return pts


def fit_line(pts, lo, hi):
    ts = np.array([tt / 10.0 for tt in sorted(pts) if lo <= tt / 10.0 <= hi])
    P = np.array([pts[round(t * 10)] for t in ts])
    A = np.stack([np.ones_like(ts), ts], axis=1)
    coef, *_ = np.linalg.lstsq(A, P, rcond=None)
    rms = float(np.sqrt(np.mean(np.sum((A @ coef - P) ** 2, axis=1))))
    return coef[1], len(ts), rms


def main():
    w, p = load(MOVER), load(PINNED)

    # the "stationary wall": Pembroke's drift over the event
    tts = [tt for tt in sorted(p) if PIN_WIN[0] <= tt / 10.0 <= PIN_WIN[1]]
    drift = float(np.linalg.norm(p[tts[-1]] - p[tts[0]]))
    span = (tts[-1] - tts[0]) / 10.0
    print(f"{PINNED}: {100 * drift:.1f} cm net displacement over {span:.1f} s "
          f"-> pinned against the net (box z ~ 0.07 m)")

    out = {"mover": MOVER, "pinned": PINNED,
           "pinned_drift_cm_over_s": [round(100 * drift, 1), span]}
    v = {}
    for ph, (lo, hi) in (("pre", PRE), ("post", POST)):
        vv, n, rms = fit_line(w, lo, hi)
        v[ph] = vv
        vn = float(vv @ NET_N)
        out[ph] = {"fixes": n, "fit_rms_cm": round(100 * rms, 2),
                   "v_mps": vv.round(4).tolist(),
                   "speed_mps": round(float(np.linalg.norm(vv)), 4),
                   "v_net_normal_mps": round(vn, 4)}
        print(f"{ph:4s} ({n} fixes, rms {100 * rms:.1f} cm): "
              f"v {vv.round(3)}  speed {np.linalg.norm(vv):.3f} m/s")

    e_speed = float(np.linalg.norm(v["post"]) / np.linalg.norm(v["pre"]))
    ke = e_speed ** 2
    out["effective_restitution_speed_ratio"] = round(e_speed, 3)
    out["kinetic_energy_retained"] = round(ke, 3)
    print(f"\neffective restitution (speed ratio off robot+net) = {e_speed:.2f}, "
          f"KE retained {100 * ke:.0f}%")

    path = REPO / "motion/vej02_contact.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
