"""Fit each suspended robot's swing (period and damping) from 2D tag tracks.

Period and damping ratio are scale-free, so they can be measured from pixel
tracks before the cameras are calibrated. For every robot, camera and tag, the
tag-centre track is split into continuous segments; each long segment gets a
damped-sinusoid fit along its main swing direction:

    s(t) = A exp(-zeta * w0 * t) cos(wd * t + phi) + c,   wd = w0 * sqrt(1 - zeta^2)

The swing period is compared with a simple pendulum of the measured string
length plus the attachment-to-centre-of-mass offset:  T = 2 pi sqrt(L / g).

Usage:
    python motion/fit_pendulum.py output/2026-09-29_* --rig rigs/2026-10-15_arena.json
Writes motion/pendulum_fit.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

G = 9.81
# robots.json name -> rig string-length key
STRING_KEYS = {"Robot A (tags 0-2)": "Robot A (black/white)",
               "Robot B (tags 3-5)": "Robot B (pink/yellow)",
               "Robot 7": "Robot 7 (orange/red)"}


def damped(t, A, zeta, w0, phi, c):
    zeta = np.clip(zeta, 0, 0.99)
    return A * np.exp(-zeta * w0 * t) * np.cos(w0 * np.sqrt(1 - zeta ** 2) * t + phi) + c


def segments(frames, xy, max_gap):
    """Split a track into runs with gaps of at most max_gap frames (gaps interpolated)."""
    order = np.argsort(frames)
    frames, xy = frames[order], xy[order]
    breaks = np.flatnonzero(np.diff(frames) > max_gap) + 1
    for f, p in zip(np.split(frames, breaks), np.split(xy, breaks)):
        if len(f) < 2:
            continue
        full = np.arange(f[0], f[-1] + 1)
        yield full, np.c_[np.interp(full, f, p[:, 0]), np.interp(full, f, p[:, 1])]


def fit_segment(t, xy):
    """Damped-sinusoid fit along the main swing axis; returns (period_s, zeta, rel_rmse) or None."""
    p = xy - xy.mean(0)
    axis = np.linalg.svd(p, full_matrices=False)[2][0]
    s = p @ axis
    # initial frequency from the FFT peak in 0.2-2 Hz
    dt = t[1] - t[0]
    spec = np.abs(np.fft.rfft(s * np.hanning(len(s))))
    freqs = np.fft.rfftfreq(len(s), dt)
    band = (freqs > 0.2) & (freqs < 2.0)
    if not band.any():
        return None
    f0 = freqs[band][np.argmax(spec[band])]
    A0 = np.percentile(np.abs(s), 95)
    try:
        popt, _ = curve_fit(damped, t - t[0], s, p0=[A0, 0.01, 2 * np.pi * f0, 0, 0],
                            bounds=([0, 0, 2 * np.pi * 0.2, -10, -np.inf], [np.inf, 0.5, 2 * np.pi * 2, 10, np.inf]),
                            maxfev=20000)
    except RuntimeError:
        return None
    A, zeta, w0 = popt[:3]
    resid = s - damped(t - t[0], *popt)
    rel = float(np.sqrt(np.mean(resid ** 2)) / (A + 1e-9))
    wd = w0 * np.sqrt(1 - min(zeta, 0.99) ** 2)
    return 2 * np.pi / wd, float(zeta), rel, float(A)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="detection output folders (one per camera)")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--min-seconds", type=float, default=8.0, help="shortest segment to fit")
    ap.add_argument("--max-gap", type=int, default=12, help="largest gap (frames) bridged by interpolation")
    ap.add_argument("--com-offset-m", type=float, default=0.055,
                    help="string attachment to robot centre of mass (default: half the enclosure height)")
    ap.add_argument("--out", default="motion/pendulum_fit.json")
    args = ap.parse_args()

    robots = json.loads(Path(args.robots).read_text())
    t2r = {t: r for r, tags in robots.items() for t in tags}
    rig = json.loads(Path(args.rig).read_text())
    strings = rig["robots"]["string_length_m"]

    fits = defaultdict(list)
    for folder in args.folders:
        folder = Path(folder)
        summary = json.loads((folder / "summary.json").read_text())
        fps = summary["fps"]
        tracks = defaultdict(list)
        with open(folder / "detections.csv") as fh:
            for r in csv.DictReader(fh):
                key = f"{r['family']}:{r['tag_id']}"
                if key in t2r:
                    tracks[(t2r[key], key)].append((int(r["frame"]), float(r["cx"]), float(r["cy"])))
        all_frames = np.unique([f for rows in tracks.values() for f, _, _ in rows])
        step = int(np.median(np.diff(all_frames))) if len(all_frames) > 1 else 1  # detection stride
        for (robot, key), rows in tracks.items():
            a = np.array(rows)
            for full, xy in segments(a[:, 0].astype(int), a[:, 1:], args.max_gap * step):
                if len(full) / fps < args.min_seconds:
                    continue
                r = fit_segment(full / fps, xy)
                if r and r[2] < 0.35:  # keep segments the damped sinusoid actually explains
                    fits[robot].append({"camera": folder.name, "tag": key, "seconds": round(len(full) / fps, 1),
                                        "period_s": r[0], "zeta": r[1], "fit_rel_rmse": r[2]})

    out = {}
    print(f"{'robot':20s} {'segments':>8s} {'period (s)':>14s} {'damping ζ':>12s} {'pred T (s)':>10s} {'implied L (m)':>13s}")
    for robot in robots:
        fs = fits.get(robot, [])
        L = strings.get(STRING_KEYS.get(robot, ""), None)
        pred = 2 * np.pi * np.sqrt((L + args.com_offset_m) / G) if L else None
        if not fs:
            print(f"{robot:20s} {0:8d}  (no segment long enough)")
            out[robot] = {"segments": 0, "string_m": L}
            continue
        P = np.array([f["period_s"] for f in fs])
        Z = np.array([f["zeta"] for f in fs])
        good = np.abs(P - np.median(P)) < 5 * 1.4826 * np.median(np.abs(P - np.median(P))) + 0.02
        P, Z = P[good], Z[good]  # drop segments locked onto the wrong frequency
        Tm = float(np.median(P))
        implied_L = G * (Tm / (2 * np.pi)) ** 2
        print(f"{robot:20s} {len(P):8d} {Tm:7.3f} ±{np.std(P):.3f} {np.median(Z):8.4f} ±{np.std(Z):.4f} "
              f"{pred if pred else float('nan'):10.3f} {implied_L:13.3f}")
        out[robot] = {
            "segments": int(len(P)), "segments_rejected": int((~good).sum()), "period_s_median": Tm, "period_s_std": float(np.std(P)),
            "omega0_rad_s": 2 * np.pi / Tm, "zeta_median": float(np.median(Z)), "zeta_std": float(np.std(Z)),
            "string_m": L, "predicted_period_s": pred, "implied_pendulum_length_m": implied_L,
            "decay_time_constant_s": float(1 / (np.median(Z) * 2 * np.pi / Tm)) if np.median(Z) > 0 else None,
            "fits": fs,
        }
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
