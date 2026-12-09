"""Filter E-HJ: Filter E v2 with the evade heading taken from an HJ value function.

Everything in Filter E v2 (evade_filter.py) is unchanged -- the future-window
counterfactual-gain scoring, the lockout, the 1.0 s burn at the robot's own
thrust, the certificate check on the resulting joint action -- except the
commanded direction. E v2 burns AWAY FROM THE NEAREST ESTIMATED ROBOT (a hand
design). E-HJ burns in the direction that maximises a pairwise Hamilton-Jacobi
value: the worst-case smallest future distance to the robot's most endangered
partner, over the 3 s horizon, with the maneuver model of Assumption A2.

Game (per pair, in Filter B's exact 3D reduction r, v_r, v_t of the relative
motion; reach_filter.py):

  controller    the evading robot's thrust, magnitude a_T (its own measured
                thrust) or 0, available only during the burn window
                [reorient_s, reorient_s + burn_s) of the maneuver: the first
                reorient_s = 1.0 s is the flywheel slew (coast), then the burn,
                then coast to the end of the horizon
  disturbance   drag on both robots as a bounded relative acceleration
                |d| <= 2 c v_max^2 (Filter B's set), AND the heading error of
                the burn: the thrust is applied up to theta_2 = 30 deg off the
                commanded direction, worst case over the cone (in-plane and
                out-of-plane samples). The other robot is modelled as coasting:
                its own burns are granted or refused by the certificate, not by
                this game (making it adversarial at equal thrust collapses the
                value to the coast value and the argmax to grid noise; see the
                notes).
  value         W_k(x) = worst-case min over the remaining k steps of r,
                semi-Lagrangian DP on the 76 x 61 x 31 grid, dt 0.05 s, 60
                steps; during the burn stage W_k = min(r, max_phi min_{cone,d}
                W_{k-1}(step)), otherwise W_k = min(r, min_d W_{k-1}(step)).

Why one in-plane angle phi suffices (the plane spanned by r and the relative
velocity w): the reduced state is (r, v_r, v_t). For a fixed radial component
of the thrust, an in-plane tangential component a_t yields v_t + a_t dt, an
out-of-plane one yields sqrt(v_t^2 + (a_n dt)^2) <= v_t + a_n dt, and the
coast value is nondecreasing in v_t (checked on hj_table.npz: 100 % of cells),
so no out-of-plane direction beats the in-plane one with the same radial
component. When v_t = 0 the plane is undefined and every perpendicular is
equivalent. The 30 deg heading error is still sampled out of plane, because the
DISTURBANCE may leave the plane.

What the DP does not capture (stated, not hidden): the heading is chosen once,
at the command time, and held in inertial space through the burn; the DP's
control stage picks phi in the ROTATING (r_hat, t_hat) frame at every burn
step (a feedback law). The reduction has no state for the inertial heading, so
the table is optimistic about what one fixed heading achieves. The online
lookup predicts the relative state at burn start by 1.0 s of drag-free
coasting and reads the argmax phi there, in that frame. Adding the relative
heading as a fourth state (the professor's suggestion) removes this gap and is
listed as future work. The heading only PROPOSES: the result still passes
through E v2's certificate, so nothing here weakens an existing check.

Guarantee: pairwise and heuristic for the fleet (exactly Filter B's standing).

Usage:
    python safety/evade_hj.py --build 0.0875 0.067 0.061 0.055   # tables by a_T (m/s^2)
    python safety/evade_hj.py --plot 0.0875                        # value slice figure
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Bounds  # noqa: E402
from evade_filter import EvadeFilter  # noqa: E402
from reach_filter import (DT_HJ, NR, NT, NV, R_MAX, V_MAX, axes, disturbance_set,  # noqa: E402
                          step_invariants, to_index)

TABLE_DIR = Path(__file__).resolve().parent / "hj_evade_tables"
N_PHI = 24


def table_path(a_T):
    return TABLE_DIR / f"evade_aT{a_T:.3f}.npz"


def cone_controls(a_T, phi, cone_deg):
    """Relative accelerations the burn may actually produce for commanded in-plane
    angle phi: exact, +-cone in plane, cone out of plane (sign irrelevant by symmetry)."""
    c = np.radians(cone_deg)
    return [a_T * np.array([np.cos(phi), np.sin(phi), 0.0]),
            a_T * np.array([np.cos(phi + c), np.sin(phi + c), 0.0]),
            a_T * np.array([np.cos(phi - c), np.sin(phi - c), 0.0]),
            a_T * np.array([np.cos(c) * np.cos(phi), np.cos(c) * np.sin(phi), np.sin(c)])]


def build(a_T, bounds: Bounds, reorient_s=1.0, burn_s=1.0, cone_deg=30.0, n_phi=N_PHI, path=None, log=print):
    path = path or table_path(a_T)
    TABLE_DIR.mkdir(exist_ok=True)
    A = 2 * bounds.a_drag
    K = int(round(bounds.horizon / DT_HJ))
    R, VR, VT = np.meshgrid(*axes(), indexing="ij")
    dists = disturbance_set(A)
    phis = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    W = R.copy()           # evade value
    Wc = R.copy()          # coast value (same DP without control), for the gain
    phi_at = {}            # k -> argmax phi index (int8 grid) at control steps
    t0 = time.time()
    k_burn0 = None
    for k in range(1, K + 1):
        t_fwd = bounds.horizon - k * DT_HJ          # forward time at which this step starts
        burn = reorient_s - 1e-9 <= t_fwd < reorient_s + burn_s - 1e-9
        # coast value
        Wc = np.minimum(R, np.min([map_coordinates(Wc, to_index(*step_invariants(R, VR, VT, d, DT_HJ)),
                                                   order=1, mode="nearest") for d in dists], axis=0))
        if burn:
            best, arg = None, None
            for ip, phi in enumerate(phis):
                worst = None
                for u in cone_controls(a_T, phi, cone_deg):
                    for d in dists:
                        val = map_coordinates(W, to_index(*step_invariants(R, VR, VT, u + d, DT_HJ)),
                                              order=1, mode="nearest")
                        worst = val if worst is None else np.minimum(worst, val)
                if best is None:
                    best, arg = worst, np.zeros(R.shape, np.int8)
                else:
                    better = worst > best
                    best = np.where(better, worst, best)
                    arg = np.where(better, ip, arg)
            W = np.minimum(R, best)
            phi_at[k] = arg
            k_burn0 = k   # last control step processed = the burn START (backward order)
        else:
            W = np.minimum(R, np.min([map_coordinates(W, to_index(*step_invariants(R, VR, VT, d, DT_HJ)),
                                                      order=1, mode="nearest") for d in dists], axis=0))
        log(f"\r   E-HJ a_T={a_T:.3f}: step {k}/{K} {'burn ' if burn else 'coast'} ({time.time() - t0:.0f}s)")
    log("")
    np.savez_compressed(path, W=W.astype(np.float32), W_coast=Wc.astype(np.float32),
                        phi_argmax=phi_at[k_burn0], W_burn0=None or np.float32(0),
                        phis=phis, k_burn0=k_burn0, a_T=a_T, A=A, dt=DT_HJ, horizon=bounds.horizon,
                        reorient_s=reorient_s, burn_s=burn_s, cone_deg=cone_deg)
    return path


class EvadeHJFilter(EvadeFilter):
    name = "fleet_evade_hj"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.stats["hj_headings"] = 0
        self._tables = {}
        self._phis = None

    def _table(self, a_T):
        key = round(float(a_T), 3)
        if key not in self._tables:
            p = table_path(key)
            if not p.exists():
                build(key, self.b, self.reorient_s, self.burn_s, self.cone_deg)
            d = np.load(p)
            self._tables[key] = d["phi_argmax"]
            self._phis = d["phis"]
        return self._tables[key]

    def hj_heading(self, i, j, est):
        """Evade heading for robot i against partner j from the value table."""
        P = est["p"][j] - est["p"][i]
        V = est["v"][j] - est["v"][i]
        P1 = P + V * self.reorient_s                    # relative state at burn start (drag-free coast)
        r = float(np.linalg.norm(P1))
        if r < 1e-6:
            return None
        rhat = P1 / r
        vr = float(V @ rhat)
        Vt = V - vr * rhat
        vt = float(np.linalg.norm(Vt))
        if vt > 1e-6:
            that = Vt / vt
        else:  # plane undefined: any perpendicular
            a = np.array([1.0, 0, 0]) if abs(rhat[0]) < 0.9 else np.array([0, 1.0, 0])
            that = np.cross(rhat, a)
            that /= np.linalg.norm(that)
        tab = self._table(self.a_burn[i])
        ip = int(map_coordinates(tab.astype(np.float32), to_index(np.array([r]), np.array([vr]), np.array([vt])),
                                 order=0, mode="nearest")[0])
        phi = self._phis[ip]
        # the table's control is the RELATIVE acceleration a_j - a_i; only i thrusts
        return -(np.cos(phi) * rhat + np.sin(phi) * that)

    def prepare(self, s, est):
        super().prepare(s, est)          # balls0/1, the away-direction evade balls (fallback)
        n = self.n
        for i in range(n):
            if self.a_burn[i] <= 0:
                continue
            # most endangered partner under the all-coast fallback
            worst, j_w = np.inf, None
            for j in range(n):
                if j == i:
                    continue
                h = self.pair_h(self.balls0[i], self.balls0[j])
                if h < worst:
                    worst, j_w = h, j
            if j_w is None:
                continue
            d = self.hj_heading(i, j_w, est)
            if d is None:
                continue
            self.evade_dirs[i] = d
            self.balls2[i] = self.evade_ball(i, self.balls0[i], d)
            self.stats["hj_headings"] += 1


def plot(a_T, out=None, vt_fixed=0.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = np.load(table_path(a_T))
    r_ax, vr_ax, vt_ax = axes()
    kt = int(np.argmin(np.abs(vt_ax - vt_fixed)))
    W, Wc, arg, phis = d["W"], d["W_coast"], d["phi_argmax"], d["phis"]
    gain = (W - Wc)[:, :, kt]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    im = ax[0].pcolormesh(vr_ax, r_ax, gain, shading="nearest", cmap="viridis")
    ax[0].set_xlabel("closing speed $v_r$ (m/s), negative = approaching")
    ax[0].set_ylabel("distance r (m)")
    ax[0].set_title(f"value gain of the evade over coasting, $v_t$ = {vt_ax[kt]:.2f} m/s", loc="left", fontsize=10)
    fig.colorbar(im, ax=ax[0], label="min future distance gained (m)")
    ax[0].set_ylim(0, 1.5)
    # argmax phi arrows at the burn start, sub-sampled
    rr, vv = np.meshgrid(r_ax[::6], vr_ax[::6], indexing="ij")
    ph = phis[arg[::6, ::6, kt]]
    ax[1].quiver(vv, rr, np.sin(ph), np.cos(ph), angles="xy", scale=28, width=0.004, color="#2F6DB3")
    ax[1].set_xlabel("closing speed $v_r$ (m/s)")
    ax[1].set_ylabel("distance r (m)")
    ax[1].set_ylim(0, 1.5)
    ax[1].set_title("chosen evade angle (up = radially away, right = along $v_t$)", loc="left", fontsize=10)
    fig.suptitle(f"E-HJ value at the burn start, $a_T$ = {a_T:.3f} m/s$^2$, 1.0 s slew, 1.0 s burn, 30° cone, drag disturbance",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    out = out or str(TABLE_DIR / f"evade_slice_aT{a_T:.3f}.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", nargs="*", type=float, help="thrust accelerations a_T (m/s^2) to build tables for")
    ap.add_argument("--plot", type=float)
    ap.add_argument("--log", default=None, help="progress log file (default: stdout)")
    args = ap.parse_args()
    b = Bounds.from_error_model(str(Path(__file__).resolve().parent.parent / "tracks/error_model.json"))
    logf = open(args.log, "a", buffering=1) if args.log else None
    log = (lambda m: (print(m, file=logf, flush=True))) if logf else (lambda m: print(m, end="", flush=True))
    if args.build:
        for a_T in args.build:
            a_T = round(a_T, 3)
            if table_path(a_T).exists():
                log(f"   E-HJ a_T={a_T:.3f}: cached\n")
                continue
            build(a_T, b, log=log)
            log(f"   -> {table_path(a_T)}\n")
    if args.plot:
        plot(round(args.plot, 3))
