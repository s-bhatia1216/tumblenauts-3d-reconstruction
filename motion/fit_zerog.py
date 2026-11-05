"""Refit the free-floating motion parameters from 3D tracks (for the ZeroG flight).

Fits the two simulator parameters that cannot come from the arena (there the
robots hang on strings): the quadratic drag coefficient and the net
restitution. Both fits use positions only, so they run directly on the output
of tracks/relative_tracks.py once the flight footage is processed.

  drag         while a robot coasts, dv/dt = -c v^2, so 1/v grows linearly:
               1/v(t) = 1/v0 + c t. Windows with no thrust and no bounce are
               found by requiring the speed to decay and the robot to stay away
               from the net; c is the median slope of 1/v over those windows.
  restitution  a bounce is a sign flip of the wall-normal velocity next to a
               wall; restitution is the median speed ratio out/in around it.

Run and tumble timing is better taken from firmware logs than from vision, so
it is not fitted here.

Self-test (no flight data needed): simulate microgravity episodes with the
measured camera noise, write tracks in the same format, refit, and compare
with the true simulator values.

Usage:
    python motion/fit_zerog.py --selftest
    python motion/fit_zerog.py --tracks tracks/<session>/per_camera_tracks.csv \
        --fps 59.94 --box 2.0 2.0 2.0 --out motion/zerog_fit.json
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))

RADIUS = 0.0451


def smooth(p, k_med=9, k_avg=61):
    """Median filter (kills single-frame outliers), then a 1 s moving average.

    The decay being fitted has a 30 s timescale, so 1 s of smoothing does not
    bias it, and it is needed: differentiating cm-level noise at 60 Hz gives
    velocity noise far larger than the drag deceleration (~0.007 m/s^2)."""
    out = p.copy()
    h = k_med // 2
    for a in range(3):
        col = p[:, a]
        med = np.array([np.median(col[max(0, i - h):i + h + 1]) for i in range(len(col))])
        out[:, a] = np.convolve(med, np.ones(k_avg) / k_avg, mode="same")
    return out


def velocity(t, p):
    v = np.gradient(p, t, axis=0)
    return v


def corrected_speed(v):
    """Speed with the camera-noise floor removed.

    Position noise adds a speed floor in quadrature (the robots sit still often,
    so the 10th-percentile speed measures that floor). Without the correction
    the apparent decay flattens at low speed and drag is underestimated."""
    s = np.linalg.norm(v, axis=1)
    floor = np.percentile(s, 10)
    return np.sqrt(np.maximum(s ** 2 - floor ** 2, 1e-6))


def wall_gap(p, box):
    return np.min(np.minimum(p - RADIUS, np.array(box) - RADIUS - p), axis=1)


def fit_drag(t, p, box, win_s=6.0, margin=0.12):
    """Slopes of 1/v over wall-free windows with usable speed. Returns a list.

    No gate on the slope itself (that would be circular); thrusting windows
    show up as negative slopes and are handled by taking the median outside.
    Self-test recovery: within about 15%, with a wide spread (few windows)."""
    ps = smooth(p)
    v = corrected_speed(velocity(t, ps))
    gap = wall_gap(ps, box)
    dt = np.median(np.diff(t))
    w = max(int(win_s / dt), 8)
    slopes = []
    for i in range(0, len(t) - w, max(int(1.0 / dt), 1)):
        tw, vw = t[i:i + w], v[i:i + w]
        if gap[i:i + w].min() < margin or vw.min() < 0.12 or vw.max() > 1.0:
            continue
        A = np.vstack([tw - tw[0], np.ones_like(tw)]).T
        (c, b), *_ = np.linalg.lstsq(A, 1.0 / vw, rcond=None)
        slopes.append(float(c))
    return slopes


def fit_restitution(t, p, box, near=0.05, pre=(-0.6, -0.15), post=(0.15, 0.6)):
    """Median out/in speed ratio across detected wall bounces. Returns (e, n_bounces).

    Light smoothing only: a bounce is a sharp event, and a long average smears
    the outgoing speed into the incoming window (self-test: 1 s smoothing
    biased restitution from 0.5 to 0.76; 0.25 s keeps it near 0.5)."""
    ps = smooth(p, k_avg=15)
    v = velocity(t, ps)
    speed = corrected_speed(v)
    box = np.array(box, float)
    events = []
    for a in range(3):
        for wall, sign in ((RADIUS, 1.0), (box[a] - RADIUS, -1.0)):
            close = np.abs(ps[:, a] - wall) < near + 0.05
            flip = (sign * v[:-1, a] < 0) & (sign * v[1:, a] > 0)
            idx = np.flatnonzero(close[:-1] & flip)
            events.extend(t[idx])
    events = sorted(events)
    ratios = []
    for i, te in enumerate(events):
        if (i > 0 and te - events[i - 1] < 0.8) or (i + 1 < len(events) and events[i + 1] - te < 0.8):
            continue  # overlapping bounces (corner hits)
        m_in = (t >= te + pre[0]) & (t <= te + pre[1])
        m_out = (t >= te + post[0]) & (t <= te + post[1])
        if m_in.sum() < 5 or m_out.sum() < 5:
            continue
        s_in, s_out = np.median(speed[m_in]), np.median(speed[m_out])
        if s_in > 0.1:
            ratios.append(s_out / s_in)
    return (float(np.median(ratios)) if ratios else np.nan), len(ratios)


def fit_streams(streams, box):
    """streams: list of (t, p). Pools window/bounce estimates across robots and cameras."""
    drags, bounces = [], []
    n_b = 0
    for t, p in streams:
        drags += fit_drag(t, p, box)
        e, nb = fit_restitution(t, p, box)
        if nb:
            bounces += [e] * nb
            n_b += nb
    d = np.array(drags)
    return {"drag_coeff": float(np.median(d)) if len(d) else None,
            "drag_iqr": [float(np.percentile(d, 25)), float(np.percentile(d, 75))] if len(d) else None,
            "drag_windows": int(len(d)),
            "wall_restitution": float(np.median(bounces)) if bounces else None, "bounces": n_b}


def load_tracks(path, fps):
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(list)
    for r in rows:
        by[(r["camera"], r["robot"])].append((float(r["frame"]) / fps,
                                              [float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]))
    streams = []
    for k, pts in by.items():
        pts.sort()
        t = np.array([x[0] for x in pts])
        p = np.array([x[1] for x in pts])
        # split at gaps longer than 1 s (robot unseen)
        cuts = np.flatnonzero(np.diff(t) > 1.0)
        for a, b in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
            if b - a > 240:
                streams.append((t[a:b], p[a:b]))
    return streams


def selftest(seeds=(1, 2, 3, 4, 5, 6), seconds=240.0):
    from tumblesim import Config, Simulator, SensorModel
    err = str(ROOT / "tracks/error_model.json")
    streams, truth = [], None
    for seed in seeds:
        cfg = Config(error_model_json=err, blind_spots_json=str(ROOT / "motion/blind_spots_2026-09-29.json"),
                     seed=seed, thrust_n=0.014, run_resistance=0.1)
        truth = {"drag_coeff": cfg.drag_coeff, "wall_restitution": cfg.wall_restitution}
        sim = Simulator(cfg)
        log = sim.run(seconds, log_every=4)  # 60 Hz, true positions
        noise = SensorModel(cfg, np.random.default_rng(seed + 100))
        for i in range(cfg.n_robots):
            p = log["p"][:, i] + np.array([noise.noise("trusted") for _ in range(len(log["t"]))])
            streams.append((log["t"], p))
    fit = fit_streams(streams, (2.0, 2.0, 2.0))
    report = {"true": truth, "fitted": fit,
              "drag_error_pct": 100 * abs(fit["drag_coeff"] - truth["drag_coeff"]) / truth["drag_coeff"],
              "restitution_error_pct": 100 * abs(fit["wall_restitution"] - truth["wall_restitution"])
              / truth["wall_restitution"]}
    print(json.dumps(report, indent=2))
    Path(ROOT / "motion/zerog_selftest.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tracks")
    ap.add_argument("--fps", type=float, default=59.94)
    ap.add_argument("--box", nargs=3, type=float, default=[2.0, 2.0, 2.0])
    ap.add_argument("--out", default="motion/zerog_fit.json")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    streams = load_tracks(args.tracks, args.fps)
    fit = fit_streams(streams, tuple(args.box))
    fit["source"] = args.tracks
    print(json.dumps(fit, indent=2))
    Path(args.out).write_text(json.dumps(fit, indent=2))


if __name__ == "__main__":
    main()
