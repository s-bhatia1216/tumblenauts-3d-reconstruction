"""Shared pieces for the safety filters: bounds, velocity estimation, margins.

Everything a filter uses comes from the estimate (never the true state):
  p_hat, tier       latest camera fix and which camera tier produced it
  since_seen        seconds since the last fix
  v_hat             robust velocity from the last ~1 s of fixes
and from measured or published bounds:
  e_pair[tier]      95th-percentile robot-robot distance error (tracks/error_model.json)
  a_max             max thrust 14 mN / 160 g (Ramshanker et al. 2026)
  a_drag            max drag deceleration at v_max (treated as a bounded disturbance)
  nu                velocity-estimate error bound (measured in simulation, see calibrate_nu)
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Bounds:
    d_min: float = 0.110            # m, failure distance (diameter + clearance)
    # onboard (assumed): neighbour's trusted error plus 2 x 5% of the 1 m onboard range
    e_pair: dict = field(default_factory=lambda: {"trusted": 0.136, "low_trust": 0.450, "onboard": 0.236})
    a_max: float = 0.014 / 0.16     # m/s^2, max thrust acceleration per robot
    v_max: float = 0.70             # m/s, speed bound (max seen in simulation at 14 mN: 0.66; safety/nu_calibration.json)
    drag_coeff: float = 0.0284      # 1/m
    nu: float = 0.11                # m/s, velocity-estimate error bound away from the net (p99, safety/nu_calibration.json)
    near_net_m: float = 0.20        # within this of the net a bounce may be in progress -> nu = v_max
    T_max: float = 1.70             # s, longest allowed blind spot (ODD)
    dt_ctrl: float = 0.1            # s, filter period
    horizon: float = 3.0            # s, coast horizon checked by the filters
    heading_cone_deg: float = 15.0  # error of the robot's own heading estimate (onboard IMU; assumed)
    workspace_margin_m: float = None  # ODD workspace monitor: a fix this far outside the arena box trips
                                    # an exit (None = off). Net stretch on the flight tracks is <= 0.17 m.
    workspace_persist_fixes: int = 5  # ... after this many consecutive fixes outside (stereo outliers on the
                                    # flight tracks run <= 4 fixes; the p01 escape ran 22)
    reach: str = "ball"             # reachable-set shape for the ball-based filters (coast_filter.py):
                                    # "ball" (isotropic drag term) or "segment" (drag along -v only)
    wall_growth: str = "full"       # growth of the frozen set once it may touch the net (coast_filter.py):
                                    # "full": at the pre-bounce speed bound (sound: the robot may still be
                                    # approaching at full speed when the set first touches the box);
                                    # "restitution": at e x that speed (the midterm model, reproduces
                                    # safety/out_midterm and out_v2; found unsound 2026-12-07, see
                                    # safety/tests/test_segment_containment.py)

    @property
    def a_drag(self):
        return self.drag_coeff * self.v_max ** 2

    @classmethod
    def from_error_model(cls, path, **kw):
        import json
        em = json.loads(open(path).read())
        fs = em["failure_set"]
        e = dict(fs["e_pair_m"])
        e["onboard"] = e["trusted"] + 2 * 0.05 * 1.0
        return cls(d_min=fs["d_min_m"], e_pair=e, T_max=fs["T_max_s"], **kw)


class VelocityEstimator:
    """Per-robot velocity from a robust line fit to the last `window` seconds of fixes."""

    def __init__(self, n, window=1.5, method="theil"):
        self.window = window
        self.method = method
        self.hist = [deque() for _ in range(n)]
        self.last_fix_t = np.full(n, -np.inf)

    def update(self, t, p_hat, fixed):
        """fixed[i]: robot i got a camera (or onboard) fix this step."""
        for i in range(len(self.hist)):
            if fixed[i]:
                self.hist[i].append((t, p_hat[i].copy()))
                self.last_fix_t[i] = t
            while self.hist[i] and t - self.hist[i][0][0] > self.window:
                self.hist[i].popleft()

    def velocity(self, i):
        h = self.hist[i]
        if len(h) < 4:
            return np.zeros(3), False
        t = np.array([x[0] for x in h])
        P = np.array([x[1] for x in h])
        t = t - t.mean()
        if np.ptp(t) < 0.2:
            return np.zeros(3), False
        if self.method == "theil":  # median of pairwise slopes: robust to heavy-tailed fixes
            m = len(t)
            # deterministic pairs (k, k + lag) for lags of 25-75% of the window: reproducible runs
            lags = np.unique(np.linspace(m // 4, 3 * m // 4, 8).astype(int))
            a_ = np.concatenate([np.arange(m - L) for L in lags if L > 0])
            b_ = np.concatenate([np.arange(L, m) for L in lags if L > 0])
            if len(a_) >= 20:
                return np.median((P[b_] - P[a_]) / (t[b_] - t[a_])[:, None], axis=0), True
        v = (t @ (P - P.mean(0))) / (t @ t)
        # one reweighting pass drops heavy-tailed fixes
        res = np.linalg.norm(P - P.mean(0) - np.outer(t, v), axis=1)
        keep = res <= max(3 * np.median(res), 1e-3)
        if keep.sum() >= 4 and np.ptp(t[keep]) > 0.2:
            tk, Pk = t[keep] - t[keep].mean(), P[keep]
            v = (tk @ (Pk - Pk.mean(0))) / (tk @ tk)
        return v, True


def robot_uncertainty(b: Bounds, tier, since_seen, speed_hat):
    """Position-uncertainty radius for one robot (m)."""
    tau = since_seen
    return b.e_pair[tier] / 2 + (speed_hat + b.nu) * tau + 0.5 * (b.a_max + b.a_drag) * tau ** 2
