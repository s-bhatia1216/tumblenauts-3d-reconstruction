"""Containment test for the capsule ("segment") reachable set of coast_filter.py.

Monte Carlo rollouts of the TRUE coasting dynamics, with the quadratic drag
coefficient sampled over the whole interval [0, c_max] (so neither zero nor
maximum drag is assumed to be the worst case), a velocity-estimate error of
magnitude up to nu in a random direction, a position error up to rho, and
(for the burn case) a one-period burn at a_max along a heading inside the
15 degree cone, must stay inside the set the filter builds from the
ESTIMATES, at every sampled time over the 3 s horizon. 100 % of samples.

Cases
  coast, free space      analytic drag solution s(t) = ln(1 + c|v|t)/c
  burn, free space       one control period at a_max along a cone heading, then coast
  coast, near the net    simulator-style bounce (restitution <= 0.5, scatter <= 60 deg)
  pair margins           the capsule margin is never below the ball margin

Run:   python safety/tests/test_segment_containment.py        (or pytest)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "safety"))
from common import Bounds  # noqa: E402
from coast_filter import CoastFilter, segment_distance  # noqa: E402

N = 4000
SEED = 7


def unit(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def in_ball(rng, n, rmax):
    return unit(rng, n) * (rmax * rng.random(n) ** (1 / 3))[:, None]


def point_to_segment(x, a, b):
    """distance from points x (k,3) to segments [a, b] (k,3 each)"""
    ab = b - a
    L2 = np.einsum("ij,ij->i", ab, ab)
    s = np.where(L2 > 1e-18, np.clip(np.einsum("ij,ij->i", x - a, ab) / np.where(L2 > 1e-18, L2, 1), 0, 1), 0)
    return np.linalg.norm(x - (a + s[:, None] * ab), axis=1)


def coast_truth(p0, v0, c, t):
    """exact position under p_ddot = -c |v| v (speed |v0|/(1 + c|v0|t), straight line)"""
    sp = np.linalg.norm(v0)
    if sp < 1e-12:
        return np.repeat(p0[None], len(t), 0)
    s = sp * t if c < 1e-12 else np.log1p(c * sp * t) / c
    return p0[None] + np.outer(s, v0 / sp)


def make(reach, arena=(100.0, 100.0, 100.0)):
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"), reach=reach)
    return b, CoastFilter(b, 2, arena=arena)


def check_contained(filt, ball, p_true_grid):
    """True positions at the filter's grid times inside the set (ball, or the
    intersection of capsule and ball: inside BOTH)?"""
    c, R = ball[0], ball[1]
    if len(ball) == 2:
        return np.linalg.norm(p_true_grid - c, axis=1) <= R + 1e-9
    _, R_cap, tail, R_ball = ball
    return (point_to_segment(p_true_grid, c, tail) <= R_cap + 1e-9) & \
        (np.linalg.norm(p_true_grid - c, axis=1) <= R_ball + 1e-9)


def test_coast_free_space():
    rng = np.random.default_rng(SEED)
    b, filt = make("segment")
    t = filt.t
    fails = 0
    slack = []
    for _ in range(N):
        v_true = unit(rng, 1)[0] * b.v_max * rng.random() ** 0.5
        e_v = in_ball(rng, 1, b.nu)[0]
        e_p = in_ball(rng, 1, b.e_pair["trusted"] / 2)[0]
        c = b.drag_coeff * rng.random()                      # the whole interval [0, c_max]
        p_true0 = np.full(3, 50.0)                         # middle of the 100 m test box
        p_hat, v_hat = p_true0 + e_p, v_true - e_v
        rho = b.e_pair["trusted"] / 2
        ball = filt.robot_ball(p_hat, v_hat, rho, b.nu, 0)
        P = coast_truth(p_true0, v_true, c, t)
        ok = check_contained(filt, ball, P)
        fails += int(not ok.all())
        cc, RR = ball[0], ball[1]
        tail = ball[2] if len(ball) == 4 else cc
        slack.append(float((RR - point_to_segment(P, cc, tail)).min()))
    print(f"coast, free space: {N - fails}/{N} samples contained; min slack {min(slack) * 1000:.2f} mm")
    assert fails == 0


def test_burn_free_space():
    rng = np.random.default_rng(SEED + 1)
    b, filt = make("segment")
    t = filt.t
    dt = b.dt_ctrl
    fails = 0
    for _ in range(N):
        v_true = unit(rng, 1)[0] * b.v_max * rng.random() ** 0.5
        e_v = in_ball(rng, 1, b.nu)[0]
        e_p = in_ball(rng, 1, b.e_pair["trusted"] / 2)[0]
        c = b.drag_coeff * rng.random()
        h = unit(rng, 1)[0]
        # true heading within the cone of the estimate
        ang = np.radians(b.heading_cone_deg) * rng.random()
        perp = np.cross(h, unit(rng, 1)[0]); perp /= np.linalg.norm(perp)
        h_true = np.cos(ang) * h + np.sin(ang) * perp
        p_true0 = np.full(3, 50.0)
        p_hat, v_hat = p_true0 + e_p, v_true - e_v
        rho = b.e_pair["trusted"] / 2
        ball = filt.robot_ball(p_hat, v_hat, rho, b.nu, 1, h)
        # truth: fine Euler over the burn (drag + thrust), then coast
        fine = 0.0005
        p, v = p_true0.copy(), v_true.copy()
        P = [p.copy()]
        tt = 0.0
        for k in range(1, len(t)):
            while tt < t[k] - 1e-12:
                step = min(fine, t[k] - tt)
                a = (b.a_max * h_true if tt < dt - 1e-12 else 0.0) - c * np.linalg.norm(v) * v
                v = v + a * step
                p = p + v * step
                tt += step
            P.append(p.copy())
        P = np.array(P)
        ok = check_contained(filt, ball, P)
        fails += int(not ok.all())
    print(f"burn, free space: {N - fails}/{N} samples contained")
    assert fails == 0


def test_coast_near_net(reach="segment"):
    """Robots that may reach the net within the horizon: bounce with restitution in
    [0, 0.5] and scatter up to 60 deg (sim/tumblesim.py wall model). With the
    midterm's wall growth (Bounds.wall_growth = "restitution") this test FAILS for
    both shapes: ~6-8 % of samples leave the set, by up to 0.5 m."""
    rng = np.random.default_rng(SEED + 2)
    arena = (2.0, 2.0, 2.0)
    b, filt = make(reach, arena)
    t = filt.t
    fails = 0
    bounced = 0
    lo, hi = filt.radius, np.array(arena) - filt.radius
    for _ in range(N):
        p_true0 = rng.uniform(lo + 0.3, hi - 0.3)
        v_true = unit(rng, 1)[0] * b.v_max * (0.3 + 0.7 * rng.random())
        e_v = in_ball(rng, 1, b.nu)[0]
        e_p = in_ball(rng, 1, b.e_pair["trusted"] / 2)[0]
        c = b.drag_coeff * rng.random()
        rest = 0.5 * rng.random()
        p_hat, v_hat = p_true0 + e_p, v_true - e_v
        rho = b.e_pair["trusted"] / 2
        # as base.estimate does near the net: v zeroed, nu = speed + nu  (conservative path)
        wall_gap = float(np.min(np.minimum(p_hat - filt.radius, hi - p_hat)) - rho)
        if wall_gap < b.near_net_m:
            ball = filt.robot_ball(p_hat, np.zeros(3), rho, float(np.linalg.norm(v_hat)) + b.nu, 0)
        else:
            ball = filt.robot_ball(p_hat, v_hat, rho, b.nu, 0)
        # truth with walls, fine steps
        fine = 0.001
        p, v = p_true0.copy(), v_true.copy()
        P = [p.copy()]
        tt = 0.0
        hit = False
        for k in range(1, len(t)):
            while tt < t[k] - 1e-12:
                step = min(fine, t[k] - tt)
                v = v - c * np.linalg.norm(v) * v * step
                p = p + v * step
                for ax in range(3):
                    if p[ax] < lo or p[ax] > hi[ax]:
                        hit = True
                        inward = 1.0 if p[ax] < lo else -1.0
                        p[ax] = np.clip(p[ax], lo, hi[ax])
                        spd = np.linalg.norm(v) * rest
                        out = v.copy(); out[ax] = abs(out[ax]) * inward
                        out /= np.linalg.norm(out) + 1e-12
                        for _try in range(20):
                            w = out + np.tan(np.radians(60.0)) * rng.uniform(-1, 1, 3)
                            if w[ax] * inward > 0:
                                out = w / np.linalg.norm(w)
                                break
                        v = out * spd
                tt += step
            P.append(p.copy())
        P = np.array(P)
        bounced += int(hit)
        ok = check_contained(filt, ball, P)
        fails += int(not ok.all())
    print(f"coast, near the net ({reach}): {N - fails}/{N} samples contained ({bounced} bounced)")
    assert fails == 0


def test_coast_near_net_ball():
    test_coast_near_net("ball")


def test_pair_margin_gain():
    rng = np.random.default_rng(SEED + 3)
    bb, fb = make("ball", (2.0, 2.0, 2.0))
    bs, fs = make("segment", (2.0, 2.0, 2.0))
    worse = 0
    gains = []
    for _ in range(N):
        p = rng.uniform(0.3, 1.7, (2, 3))
        v = unit(rng, 2) * (bb.v_max * rng.random(2))[:, None]
        rho = bb.e_pair["trusted"] / 2
        hb = fb.pair_h(fb.robot_ball(p[0], v[0], rho, bb.nu, 0), fb.robot_ball(p[1], v[1], rho, bb.nu, 0))
        hs = fs.pair_h(fs.robot_ball(p[0], v[0], rho, bs.nu, 0), fs.robot_ball(p[1], v[1], rho, bs.nu, 0))
        worse += int(hs < hb - 1e-9)
        gains.append(hs - hb)
    g = np.array(gains)
    print(f"pair margins (segment minus ball): median {np.median(g) * 100:+.1f} cm, p90 {np.percentile(g, 90) * 100:+.1f} cm, "
          f"max {g.max() * 100:+.1f} cm; positive in {100 * (g > 1e-9).mean():.0f} % of pairs; "
          f"below the ball in {worse}/{N} pairs")
    assert worse == 0   # the intersection with the ball makes this a theorem


def test_segment_distance_basics():
    a = np.array([[0.0, 0, 0]]); b_ = np.array([[1.0, 0, 0]])
    c = np.array([[0.5, 1.0, 0]]); d = np.array([[0.5, 2.0, 0]])
    assert abs(segment_distance(a, b_, c, d)[0] - 1.0) < 1e-12
    assert abs(segment_distance(a, a, c, c)[0] - np.sqrt(1.25)) < 1e-12       # two points
    assert abs(segment_distance(a, b_, c, c)[0] - 1.0) < 1e-12               # segment vs point
    e = np.array([[2.0, 0, 0]]); f = np.array([[3.0, 0, 0]])
    assert abs(segment_distance(a, b_, e, f)[0] - 1.0) < 1e-12               # collinear
    print("segment distance basics ok")


if __name__ == "__main__":
    test_segment_distance_basics()
    test_coast_free_space()
    test_burn_free_space()
    test_coast_near_net()
    test_coast_near_net_ball()
    test_pair_margin_gain()
    print("ALL PASSED")
