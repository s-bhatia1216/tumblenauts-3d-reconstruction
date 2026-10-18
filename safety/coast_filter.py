"""Filter A: coast-barrier safety filter (CBF-style).

Backup action: cut thrust and coast. Each robot's possible positions over the
horizon are a moving ball (centre c_i(t), radius R_i(t)):

  before it can reach the net:  c = p + v t + T(t) h,
                                R = rho + nu t + D(t) + T(t) sin(cone)
  after it may have bounced:    c frozen at the contact point,
                                R grows at the bounce speed e (|v| + nu + a dt)
                                in every direction (outgoing direction unknown)

    p, v     estimated position (extrapolated over the time unseen) and velocity
    rho      position uncertainty: camera-tier error, plus growth while unseen
    nu       velocity-estimate error bound
    T(t)     displacement from thrusting along the robot's own heading h for the
             next control period (heading known from the onboard IMU to within a
             cone; only the OUTCOME of a tumble is adversarial)
    D(t)     worst-case displacement from drag
    e        net restitution

Barrier for a pair: h = min over t in [0, T] of |c_i - c_j| - R_i - R_j - d_min.
Decision logic and logging are in base.SafetyFilter.
"""

import numpy as np

from base import SafetyFilter


class CoastFilter(SafetyFilter):
    name = "coast_barrier"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, best_effort=True):
        super().__init__(bounds, n, arena, radius, best_effort)
        self.e = restitution
        self.t = np.arange(0.0, bounds.horizon + 1e-9, 0.05)

    def robot_ball(self, p, v, rho, nu, thrust, heading=None):
        b, t = self.b, self.t
        dt = b.dt_ctrl
        D = 0.5 * b.a_drag * t ** 2
        Tt = thrust * b.a_max * np.where(t <= dt, 0.5 * t ** 2, 0.5 * dt ** 2 + dt * (t - dt))
        c = p[None, :] + np.outer(t, v)
        R = rho + nu * t + D
        if thrust:
            if heading is None:
                R = R + Tt
            else:
                c = c + np.outer(Tt, heading)
                R = R + Tt * np.sin(np.radians(b.heading_cone_deg))
        lo, hi = self.radius, self.arena - self.radius
        gap = np.min(np.minimum(c - lo, hi - c), axis=1) - R
        hit = np.flatnonzero(gap <= 0)
        if len(hit):
            k = hit[0]
            speed = np.linalg.norm(v) + nu + thrust * b.a_max * dt
            c[k:] = np.clip(c[k], lo, hi)
            R[k:] = R[k] + self.e * speed * (t[k:] - t[k])
        return c, R

    def prepare(self, s, est):
        n = self.n
        self.balls0 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 0) for i in range(n)]
        self.balls1 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 1, est["heading"][i])
                       for i in range(n)]

    def pair_h(self, bi, bj):
        (ci, Ri), (cj, Rj) = bi, bj
        return float(np.min(np.linalg.norm(ci - cj, axis=1) - Ri - Rj - self.b.d_min))

    def barrier(self, i, thrust_i, plan):
        bi = self.balls1[i] if thrust_i else self.balls0[i]
        return min((self.pair_h(bi, self.balls1[j] if plan[j] else self.balls0[j])
                    for j in range(self.n) if j != i), default=np.inf)
