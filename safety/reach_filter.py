"""Filter B: Hamilton-Jacobi reachability filter on the exact 3D reduction.

Relative motion of two coasting robots: relative position P and velocity V in
3D (6 states), with a disturbance acceleration |d| <= A (drag on both robots,
treated adversarially). Dynamics and the disturbance set are invariant under
rotations, so the value function depends only on

    r   = |P|                     distance
    v_r = V . P / |P|             closing speed (negative = approaching)
    v_t = |V - v_r P / |P||       sideways speed

an exact reduction from 6D to 3D (no approximation), solved on a grid.

W_k(x) = worst-case smallest future distance over k steps:
    W_0(x)     = r
    W_{k+1}(x) = min( r, min over d of W_k( step(x, d) ) )
(semi-Lagrangian, linear interpolation). For any failure radius d_fail the
safety value is V = W - d_fail, so one table serves every inflation.

Query: the next control period is applied explicitly (known-heading thrust),
velocity uncertainty is handled by taking the worst W over a set of velocity
samples on the uncertainty ball, and position uncertainty is subtracted.
A robot that could reach the net within the horizon is treated as moving in an
unknown direction (zero velocity, velocity uncertainty = speed + nu): bounces
never increase speed, so this ball contains every pre- and post-bounce path.

Usage (precompute once; cached in safety/hj_table.npz):
    python safety/reach_filter.py --build
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base import SafetyFilter  # noqa: E402
from common import Bounds  # noqa: E402

TABLE = Path(__file__).resolve().parent / "hj_table.npz"
R_MAX, V_MAX, DT_HJ = 3.0, 1.5, 0.05
NR, NV, NT = 76, 61, 31


def axes():
    return (np.linspace(0, R_MAX, NR), np.linspace(-V_MAX, V_MAX, NV), np.linspace(0, V_MAX, NT))


def to_index(r, vr, vt):
    return np.stack([np.clip(r, 0, R_MAX) / R_MAX * (NR - 1),
                     (np.clip(vr, -V_MAX, V_MAX) + V_MAX) / (2 * V_MAX) * (NV - 1),
                     np.clip(vt, 0, V_MAX) / V_MAX * (NT - 1)])


def step_invariants(r, vr, vt, d, dt):
    """One step of relative motion from invariant state with acceleration d=(d_r, d_t, d_n)."""
    Px, Py = r + vr * dt + 0.5 * d[0] * dt ** 2, vt * dt + 0.5 * d[1] * dt ** 2
    Pz = 0.5 * d[2] * dt ** 2
    Vx, Vy, Vz = vr + d[0] * dt, vt + d[1] * dt, d[2] * dt
    rn = np.sqrt(Px ** 2 + Py ** 2 + Pz ** 2) + 1e-12
    vrn = (Vx * Px + Vy * Py + Vz * Pz) / rn
    vtn = np.sqrt(np.maximum(Vx ** 2 + Vy ** 2 + Vz ** 2 - vrn ** 2, 0))
    return rn, vrn, vtn


def disturbance_set(A):
    dirs = [(-1, 0, 0), (1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)]
    dirs += [(-1, 1, 0), (-1, -1, 0), (1, 1, 0), (1, -1, 0), (-1, 0, 1)]
    return [A * np.array(d) / np.linalg.norm(d) for d in dirs] + [np.zeros(3)]


def build(bounds: Bounds, path=TABLE):
    A = 2 * bounds.a_drag
    K = int(round(bounds.horizon / DT_HJ))
    R, VR, VT = np.meshgrid(*axes(), indexing="ij")
    W = [R.copy()]
    nexts = [to_index(*step_invariants(R, VR, VT, d, DT_HJ)) for d in disturbance_set(A)]
    t0 = time.time()
    for k in range(K):
        prev = W[-1]
        worst = np.min([map_coordinates(prev, idx, order=1, mode="nearest") for idx in nexts], axis=0)
        W.append(np.minimum(R, worst))
        print(f"\r   HJ backup {k + 1}/{K}  ({time.time() - t0:.0f}s)", end="", flush=True)
    print()
    W = np.array(W, np.float32)
    # interpolation can make W slightly optimistic; measure against the
    # disturbance-free closest approach and keep the worst excess as a margin
    t = np.linspace(0, bounds.horizon, 121)[:, None, None, None]
    exact = np.min(np.sqrt((R + VR * t) ** 2 + (VT * t) ** 2), axis=0)
    margin = float(max((W[-1] - exact).max(), 0.0))
    np.savez_compressed(path, W=W, dt=DT_HJ, A=A, horizon=bounds.horizon, margin=margin)
    return W


class ReachFilter(SafetyFilter):
    name = "reachability"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, best_effort=True):
        super().__init__(bounds, n, arena, radius, best_effort)
        if not TABLE.exists():
            build(bounds)
        data = np.load(TABLE)
        self.W = data["W"]
        self.dt_hj = float(data["dt"])
        self.margin = float(data["margin"])  # worst interpolation optimism, subtracted from every value

    def W_at(self, k, P, V):
        r = np.linalg.norm(P, axis=-1)
        vr = np.sum(V * P, axis=-1) / np.maximum(r, 1e-9)
        vt = np.sqrt(np.maximum(np.sum(V * V, axis=-1) - vr ** 2, 0))
        out = map_coordinates(self.W[k], to_index(r, vr, vt), order=1, mode="nearest")
        return np.where(r > R_MAX, r - 0.0, out)  # beyond the grid: treat distance as the value

    def _wall_steps(self, p, v, rho, nu):
        lo, hi = self.radius, self.arena - self.radius
        gap = np.min(np.minimum(p - lo, hi - p)) - rho
        s = np.linalg.norm(v) + nu
        a = self.b.a_max
        t_wall = (-s + np.sqrt(s * s + 2 * a * max(gap, 0))) / a
        return int(np.clip(t_wall / self.dt_hj, 1, len(self.W) - 1))

    def prepare(self, s, est):
        # A robot that could reach the net within the horizon may bounce in any
        # direction. Its speed never increases at a bounce, so every path stays
        # inside a ball around its current position growing at speed + nu:
        # model it as zero velocity with velocity uncertainty speed + nu.
        est = dict(est, v=est["v"].copy(), nu=est["nu"].copy())
        K = len(self.W) - 1
        for i in range(self.n):
            if self._wall_steps(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i]) < K:
                est["nu"][i] = np.linalg.norm(est["v"][i]) + est["nu"][i]
                est["v"][i] = 0.0
        self.est = est
        self.K = K

    def pair_h(self, i, j, ti, tj):
        b, e = self.b, self.est
        dt = b.dt_ctrl
        cone = np.sin(np.radians(b.heading_cone_deg))
        P = e["p"][j] - e["p"][i]
        V = e["v"][j] - e["v"][i]
        unc_v = e["nu"][i] + e["nu"][j]
        unc_p = 0.0
        for sign, th, k in ((-1, ti, i), (1, tj, j)):
            if th:
                hd = e["heading"][k]
                if hd is None:  # heading unknown: the burn may point anywhere
                    unc_v += b.a_max * dt
                    unc_p += 0.5 * b.a_max * dt ** 2
                else:  # known-heading burn for the next control period
                    P = P + sign * 0.5 * b.a_max * dt ** 2 * hd
                    V = V + sign * b.a_max * dt * hd
                    unc_v += b.a_max * dt * cone
        P = P + V * dt  # advance through the control period
        rhat = P / max(np.linalg.norm(P), 1e-9)
        tdir = V - (V @ rhat) * rhat
        that = tdir / max(np.linalg.norm(tdir), 1e-9)
        nhat = np.cross(rhat, that)
        samples = [np.zeros(3), -rhat, rhat, that, -that, nhat, (-rhat + that) / np.sqrt(2),
                   (-rhat - that) / np.sqrt(2)]
        Vs = np.array([V + unc_v * u for u in samples])
        w = float(np.min(self.W_at(self.K, np.repeat(P[None], len(Vs), 0), Vs)))
        r0 = np.linalg.norm(e["p"][j] - e["p"][i])
        w = min(w, r0)  # include the current distance
        return w - self.margin - e["rho"][i] - e["rho"][j] - b.d_min - unc_v * dt - unc_p

    def barrier(self, i, thrust_i, plan):
        return min((self.pair_h(i, j, thrust_i, bool(plan[j])) for j in range(self.n) if j != i), default=np.inf)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    if args.build:
        b = Bounds.from_error_model("tracks/error_model.json")
        W = build(b)
        # check against the analytic straight-line closest approach (drag disturbance is small)
        R, VR, VT = np.meshgrid(*axes(), indexing="ij")
        t = np.linspace(0, b.horizon, 121)[:, None, None, None]
        exact = np.min(np.sqrt((R + VR * t) ** 2 + (VT * t) ** 2), axis=0)
        diff = W[-1] - exact
        print(f"   table {W.shape}, A = {2 * b.a_drag:.4f} m/s^2, horizon {b.horizon} s")
        print(f"   W minus disturbance-free closest approach: median {np.median(diff):+.4f} m, "
              f"min {diff.min():+.4f} m, max {diff.max():+.4f} m (should be <= 0 and small)")
