"""Harden the tag-PnP attitude into a citable measurement.

The replay (sim/flight3d.py) draws cylinder attitude from rod-camera tag PnP;
its ~37 deg cross-camera "agreement" number mixes measurement noise with real
tumbling between non-simultaneous fixes, so it must not be cited as accuracy.
This script separates the two:

  1. Per-fix noise. For each robot and each rod camera alone, the angle
     between two axis fixes vs their time separation (a structure function).
     Real tumbling vanishes as dt -> 0, so the smallest-dt bin is pure
     measurement noise: one fix's error = median angle there / sqrt(2).
  2. Cross-camera accuracy. Angle between blue_rod and pink_rod fixes within
     50 ms of each other — simultaneous to well under one tumble period, so
     this IS the honest two-camera axis error (noise of both + any rig
     rotation systematic), not motion.
  3. Tumble rates with uncertainty. The shipped AttitudeTrack rate per robot
     per parabola over the 0g window, with a 100-draw bootstrap over the
     fixes (16-84% band), plus the blue-only vs pink-only split as a
     consistency check.

Outputs motion/vej02_attitude.json and motion/vej02_attitude.png.

Usage:
    python experiments/vej02_attitude.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "reconstruction"))
import flight3d as f3  # noqa: E402

RNG = np.random.default_rng(0)
BINS = np.array([0.02, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0, 4.0])
SIMUL = 0.05           # s, "same instant" for the cross-camera comparison
MIN_FIXES = 30         # per robot per parabola for rates
BOOT = 100


def angle_deg(a, b):
    """Axis angle (sign-free: an axis is a line, not an arrow)."""
    return np.degrees(np.arccos(np.clip(np.abs(np.einsum("...i,...i->...", a, b)), 0, 1)))


def pair_angles(samples, max_dt):
    """(dt, angle) for every fix pair of one robot closer than max_dt."""
    ts = np.array([t for t, _ in samples])
    A = np.array([a for _, a in samples])
    out_dt, out_ang = [], []
    for i in range(len(ts)):
        j = np.searchsorted(ts, ts[i] + max_dt, side="right")
        if j > i + 1:
            out_dt.append(ts[i + 1:j] - ts[i])
            out_ang.append(angle_deg(A[i + 1:j], A[i]))
    if not out_dt:
        return np.array([]), np.array([])
    return np.concatenate(out_dt), np.concatenate(out_ang)


def per_camera_samples(n, para, fps):
    """{camera: {robot: [(t, axis)]}} — orientation_samples run per rod camera."""
    out = {}
    rods = f3.RODS
    try:
        for cam in rods:
            f3.RODS = (cam,)
            out[cam] = f3.orientation_samples(n, para, fps, para["ref_start_s"])
    finally:
        f3.RODS = rods
    return out


def main():
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    fps = table["fps"]

    sf = defaultdict(lambda: ([], []))      # camera -> (all dt, all angle)
    cross = []                              # simultaneous cross-camera angles
    rates = {}                              # pNN -> robot -> stats
    fix_counts = defaultdict(int)

    for para in table["parabolas"]:
        n = para["parabola"]
        per_cam = per_camera_samples(n, para, fps)
        t0, t1 = para["ref_start_s"], para["ref_end_s"]

        # 1) structure function, per camera (never across cameras)
        for cam, robots in per_cam.items():
            for rob, samples in robots.items():
                zs = [(t, a) for t, a in samples if t0 <= t <= t1]  # 0g only: free rotation
                dt, ang = pair_angles(zs, BINS[-1])
                sf[cam][0].append(dt)
                sf[cam][1].append(ang)
                fix_counts[rob] += len(zs)

        # 2) simultaneous cross-camera fixes
        blue, pink = per_cam.get("blue_rod", {}), per_cam.get("pink_rod", {})
        for rob in set(blue) & set(pink):
            tb = np.array([t for t, _ in blue[rob]])
            for tp, ap in pink[rob]:
                i = np.searchsorted(tb, tp)
                for j in (i - 1, i):
                    if 0 <= j < len(tb) and abs(tb[j] - tp) <= SIMUL:
                        cross.append(float(angle_deg(blue[rob][j][1], ap)))

        # 3) rates with bootstrap + per-camera split
        merged = f3.orientation_samples(n, para, fps, para["ref_start_s"])
        here = {}
        for rob, samples in merged.items():
            if len(samples) < MIN_FIXES:
                continue
            track = f3.AttitudeTrack(samples)
            rate = track.rate_deg_s(t0, t1)
            if rate is None:
                continue
            boots = []
            for _ in range(BOOT):
                pick = sorted(RNG.integers(0, len(samples), len(samples)))
                r = f3.AttitudeTrack([samples[i] for i in pick]).rate_deg_s(t0, t1)
                if r is not None:
                    boots.append(r)
            lo, hi = (np.percentile(boots, [16, 84]) if boots else (np.nan, np.nan))
            split = {}
            for cam in ("blue_rod", "pink_rod"):
                s = per_cam.get(cam, {}).get(rob, [])
                if len(s) >= MIN_FIXES:
                    r = f3.AttitudeTrack(s).rate_deg_s(t0, t1)
                    if r is not None:
                        split[cam] = round(r, 1)
            here[rob] = {"rate_deg_s": round(rate, 1), "ci16": round(float(lo), 1),
                         "ci84": round(float(hi), 1), "n_fixes": len(samples),
                         "per_camera": split}
        if here:
            rates[n] = here
            print(f"p{n:02d}: " + "  ".join(
                f"{f3.short(r)} {v['rate_deg_s']:.0f} [{v['ci16']:.0f},{v['ci84']:.0f}] deg/s"
                for r, v in sorted(here.items())))

    # --- reduce the structure functions ---
    sf_binned, noise = {}, {}
    for cam, (dts, angs) in sf.items():
        dt = np.concatenate(dts)
        ang = np.concatenate(angs)
        lo = np.concatenate([[0.0], BINS[:-1]])
        med = []
        for a, b in zip(lo, BINS):
            m = (dt > a) & (dt <= b)
            med.append(float(np.median(ang[m])) if m.sum() >= 30 else None)
        sf_binned[cam] = {"bin_upper_s": BINS.tolist(), "median_angle_deg":
                          [None if v is None else round(v, 2) for v in med],
                          "n_pairs": int(len(dt))}
        # The detections are strided, so dt never reaches 0: the smallest
        # populated bin still holds up to ~0.1 s of real tumble, making
        # med/sqrt(2) an UPPER BOUND on one fix's noise, not the floor itself.
        first = next((i for i, v in enumerate(med) if v is not None), None)
        if first is not None:
            noise[cam] = {"upper_bound_deg": round(med[first] / np.sqrt(2), 2),
                          "from_bin_s": float(BINS[first])}

    cross = np.array(cross)
    cross_stats = {"n": int(len(cross)),
                   "median_deg": round(float(np.median(cross)), 2),
                   "p90_deg": round(float(np.percentile(cross, 90)), 2)}
    print("\nper-fix axis noise upper bound (smallest-dt bin / sqrt2): "
          + ", ".join(f"{c} <= {v['upper_bound_deg']} deg" for c, v in noise.items()))
    print(f"cross-camera, |dt| <= {SIMUL*1000:.0f} ms: median {cross_stats['median_deg']} deg, "
          f"p90 {cross_stats['p90_deg']} deg (n={cross_stats['n']})")

    out = {
        "what_to_cite": {
            "per_fix_axis_noise_upper_bound": noise,
            "cross_camera_simultaneous": cross_stats,
            "note": "the replay's ~37 deg smoothed-track cross-camera spread mixes real "
                    "tumbling into non-simultaneous comparisons; cite the numbers above instead",
        },
        "structure_function_0g": sf_binned,
        "rates_0g_deg_s": {f"p{k:02d}": v for k, v in sorted(rates.items())},
        "method": "tag PnP (IPPE both solutions, continuity disambiguation) as in "
                  "sim/flight3d.py; structure function over 0g fixes of one camera; "
                  "rates from the shipped AttitudeTrack with a 100-draw fix bootstrap",
    }
    (ROOT / "motion/vej02_attitude.json").write_text(json.dumps(out, indent=1))

    # --- figure: structure function + rates ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    centers = np.sqrt(np.concatenate([[0.01], BINS[:-1]]) * BINS)
    for cam, col in (("blue_rod", "#3c6fb0"), ("pink_rod", "#c06080")):
        med = [np.nan if v is None else v for v in sf_binned[cam]["median_angle_deg"]]
        ax1.plot(centers, med, "o-", color=col, label=f"{cam} ({sf_binned[cam]['n_pairs']:,} pairs)")
        if cam in noise:
            ax1.axhline(noise[cam]["upper_bound_deg"] * np.sqrt(2), color=col, ls=":", lw=1)
    ax1.axhline(cross_stats["median_deg"], color="#555", ls="--", lw=1,
                label=f"cross-camera, same instant ({cross_stats['median_deg']}°)")
    ax1.set_xscale("log")
    ax1.set_xlabel("time between two fixes of the same robot (s)")
    ax1.set_ylabel("median axis angle between the fixes (deg)")
    ax1.set_title("Axis structure function (0g): noise floor at dt→0,\nreal tumble growth beyond")
    ax1.legend(fontsize=8, frameon=False)
    ax1.grid(alpha=0.25, lw=0.5)

    cols = f3.robot_colors()
    seen = set()
    for k, (n, here) in enumerate(sorted(rates.items())):
        for rob, v in sorted(here.items()):
            c = f3.display_color(cols.get(rob, "#777777"))
            lab = f3.short(rob) if rob not in seen else None
            seen.add(rob)
            ax2.errorbar(n, v["rate_deg_s"],
                         yerr=[[max(v["rate_deg_s"] - v["ci16"], 0)], [max(v["ci84"] - v["rate_deg_s"], 0)]],
                         fmt="o", ms=5, color=c, label=lab, capsize=3, lw=1.2)
    ax2.set_xlabel("parabola")
    ax2.set_ylabel("0g tumble rate (deg/s)")
    ax2.set_title("Tumble rates with bootstrap 16–84% bands")
    ax2.set_xticks(sorted(rates))
    ax2.legend(fontsize=8, frameon=False, ncol=2)
    ax2.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fig.savefig(ROOT / "motion/vej02_attitude.png", dpi=150)
    print(f"-> motion/vej02_attitude.json, motion/vej02_attitude.png")


if __name__ == "__main__":
    main()
