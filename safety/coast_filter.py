"""Filter A: coast-barrier safety filter (CBF-style).

Backup action: cut thrust and coast. Each robot's possible positions over the
horizon are a moving ball (centre c_i(t), radius R_i(t)):

  before it can reach the net:  c = p + v t + T(t) h,
                                R = rho + nu t + D(t) + T(t) sin(cone)
  after it may have bounced:    c frozen at the contact point, R grows at the
                                pre-bounce speed bound (|v| + nu + a dt) in every
                                direction (outgoing direction unknown). Growing at
                                e x that speed (Bounds.wall_growth = "restitution",
                                the midterm model) is UNSOUND: when the set first
                                touches the box the robot may still be approaching
                                the net at full speed, and did so for up to 1 s in
                                the containment test (violations up to 0.5 m).
                                With the full-speed growth, restitution drops out
                                of the argument (a bounce only ever slows the
                                robot), so the net model needs no placeholder.

    p, v     estimated position (extrapolated over the time unseen) and velocity
    rho      position uncertainty: camera-tier error, plus growth while unseen
    nu       velocity-estimate error bound
    T(t)     displacement from thrusting along the robot's own heading h for the
             next control period (heading known from the onboard IMU to within a
             cone; only the OUTCOME of a tumble is modeled as adversarial)
    D(t)     worst-case displacement from drag, D = (1/2) a_drag t^2
    e        net restitution

Reachable-set shapes (Bounds.reach, 2026-12-07, after the midterm feedback):

  "ball"     D(t) is added to the radius: drag may displace the robot anywhere
             within D of the drag-free point. Isotropic, the midterm version.
  "segment"  drag only ever acts against the robot's own velocity, so while the
             robot coasts its true position lies on the SEGMENT from the
             drag-free point c(t) back along the direction of motion, of length
             at most D(t) (exact: s(t) = ln(1 + c|v|t)/c lies between |v|t - D
             and |v|t for every drag coefficient in [0, c_max]). The set is the
             capsule {c(t) - s v_hat : 0 <= s <= D(t)} with radius
             rho + nu t + D(t) delta, where delta = 2 sin(alpha/2) and
             alpha = asin(eta / |v_hat|) is the largest angle between the true
             direction of motion and v_hat given the velocity-error bound nu
             (plus the one-period burn's delta-v, eta = nu + u a_max dt). The
             drag magnitude bound is unchanged, so every drag in [0, c_max] is
             covered: neither zero nor maximum drag is assumed to be the worst
             case. The capsule is not a subset of the ball (its back end
             reaches D delta further back), so the set used is the
             INTERSECTION of the capsule and the ball: the distance between two
             intersections is at least the largest distance between any pair of
             the containing sets, so the pair margin is the maximum over the
             four (ball/capsule) x (ball/capsule) combinations and is never
             below the ball's. Falls back to the ball alone when |v_hat| <= eta
             (direction unknown); after a possible net contact (the first time
             BOTH containing sets may touch the box) both are frozen and grow
             like the ball.
  Pair margin h = min over t of (segment-to-segment distance - R_i - R_j - d_min).
  The 0.05 s sampling argument of the midterm (radius terms convex, centre
  separation dips at most 3.4 mm between samples) carries over: every term
  added to R is convex in t, and each candidate point of a segment moves with
  relative speed at most that of the heads plus a_drag t, so the chord bound
  grows by (a_drag dt^2 / 4) < 0.01 mm.

Decision logic and logging are in base.SafetyFilter.
"""

import numpy as np

from base import SafetyFilter


def segment_distance(P0, P1, Q0, Q1):
    """Distance between segments [P0, P1] and [Q0, Q1], vectorised over axis 0.

    Closest points between two segments (Ericson, Real-Time Collision Detection
    5.1.9), with degenerate (point) segments handled, so a ball is a segment of
    zero length.
    """
    d1 = P1 - P0
    d2 = Q1 - Q0
    r = P0 - Q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    eps = 1e-18
    denom = a * e - b * b
    # general case; s from the denominator, then clamp and recompute t
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1.0), 0.0)
    # clamp t, recompute s where needed
    t_lo, t_hi = t < 0.0, t > 1.0
    t = np.clip(t, 0.0, 1.0)
    s_new = np.where(a > eps, np.clip((t * b - c) / np.where(a > eps, a, 1.0), 0.0, 1.0), 0.0)
    s = np.where(t_lo | t_hi, s_new, s)
    # both degenerate
    s = np.where((a <= eps) & (e <= eps), 0.0, s)
    # P degenerate: s = 0, t = clamp(f / e)
    s = np.where(a <= eps, 0.0, s)
    t = np.where((a <= eps) & (e > eps), np.clip(f / np.where(e > eps, e, 1.0), 0.0, 1.0), t)
    # Q degenerate: t = 0, s = clamp(-c / a)
    t = np.where(e <= eps, 0.0, t)
    s = np.where((e <= eps) & (a > eps), np.clip(-c / np.where(a > eps, a, 1.0), 0.0, 1.0), s)
    cp = P0 + s[:, None] * d1
    cq = Q0 + t[:, None] * d2
    return np.linalg.norm(cp - cq, axis=1)


def _reps(b):
    """(axis start, axis end, radius) for each set containing the robot:
    a ball is (c, R); a capsule-and-ball intersection is (c, R_cap, tail, R_ball)."""
    if len(b) == 2:
        return [(b[0], b[0], b[1])]
    return [(b[0], b[2], b[1]), (b[0], b[0], b[3])]


def set_clearance(bi, bj):
    """Worst-case clearance curve between two reachable sets: separation of the
    centre sets minus both radii, maximised over the containing-set pairs."""
    if len(bi) == 2 and len(bj) == 2:
        return np.linalg.norm(bi[0] - bj[0], axis=1) - bi[1] - bj[1]
    best = None
    for a0, a1, Ra in _reps(bi):
        for b0, b1, Rb in _reps(bj):
            cur = segment_distance(a0, a1, b0, b1) - Ra - Rb
            best = cur if best is None else np.maximum(best, cur)
    return best


class CoastFilter(SafetyFilter):
    name = "coast_barrier"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, best_effort=True):
        super().__init__(bounds, n, arena, radius, best_effort)
        self.e = restitution
        self.t = np.arange(0.0, bounds.horizon + 1e-9, 0.05)
        self.reach = getattr(bounds, "reach", "ball")
        self.wall_growth = getattr(bounds, "wall_growth", "full")

    def robot_ball(self, p, v, rho, nu, thrust, heading=None):
        """Reachable set of one robot over the horizon: (c, R) for a ball, or
        (c, R_cap, tail, R_ball) for the intersection of the capsule with axis
        [c, tail] and radius R_cap and the ball of radius R_ball around c."""
        b, t = self.b, self.t
        dt = b.dt_ctrl
        D = 0.5 * b.a_drag * t ** 2
        Tt = thrust * b.a_max * np.where(t <= dt, 0.5 * t ** 2, 0.5 * dt ** 2 + dt * (t - dt))
        c = p[None, :] + np.outer(t, v)
        R0 = rho + nu * t
        speed = float(np.linalg.norm(v))
        eta = nu + thrust * b.a_max * dt          # velocity-direction uncertainty (m/s)
        R_ball = R0 + D
        tail = R_cap = None
        if self.reach == "segment" and speed > eta:
            alpha = np.arcsin(min(1.0, eta / speed))
            delta = 2.0 * np.sin(alpha / 2.0)     # |v_true_hat - v_hat| <= delta
            tail = c - np.outer(D, v / speed)
            R_cap = R0 + D * delta
        if thrust:
            if heading is None:
                R_ball = R_ball + Tt
                if tail is not None:
                    R_cap = R_cap + Tt
            else:
                shift = np.outer(Tt, heading)
                c = c + shift
                cone = Tt * np.sin(np.radians(b.heading_cone_deg))
                R_ball = R_ball + cone
                if tail is not None:
                    tail = tail + shift
                    R_cap = R_cap + cone
        lo, hi = self.radius, self.arena - self.radius
        head_gap = np.min(np.minimum(c - lo, hi - c), axis=1)
        hit_ball = np.flatnonzero(head_gap - R_ball <= 0)
        k = hit_ball[0] if len(hit_ball) else None
        if tail is not None:
            gap_cap = np.minimum(head_gap, np.min(np.minimum(tail - lo, hi - tail), axis=1)) - R_cap
            hit_cap = np.flatnonzero(gap_cap <= 0)
            # the intersection may touch the box only once both containing sets do
            k = None if (k is None or not len(hit_cap)) else max(k, hit_cap[0])
        if k is not None:
            speed_b = speed + nu + thrust * b.a_max * dt
            if self.wall_growth == "restitution":
                speed_b *= self.e
            if tail is not None:
                # freeze as is (no clip: the box projection of a segment is not a segment)
                c[k:] = c[k]
                tail[k:] = tail[k]
                R_cap[k:] = R_cap[k] + speed_b * (t[k:] - t[k])
            else:
                c[k:] = np.clip(c[k], lo, hi)
            R_ball[k:] = R_ball[k] + speed_b * (t[k:] - t[k])
        return (c, R_ball) if tail is None else (c, R_cap, tail, R_ball)

    def prepare(self, s, est):
        n = self.n
        self.balls0 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 0) for i in range(n)]
        self.balls1 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 1, est["heading"][i])
                       for i in range(n)]

    def pair_curve(self, bi, bj):
        return set_clearance(bi, bj) - self.b.d_min

    def pair_h(self, bi, bj):
        return float(np.min(self.pair_curve(bi, bj)))

    def barrier(self, i, thrust_i, plan):
        bi = self.balls1[i] if thrust_i else self.balls0[i]
        return min((self.pair_h(bi, self.balls1[j] if plan[j] else self.balls0[j])
                    for j in range(self.n) if j != i), default=np.inf)
