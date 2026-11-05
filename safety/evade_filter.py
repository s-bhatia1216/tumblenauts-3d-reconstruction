"""Filter E: Filter P plus a commanded evasive tumble (flywheel reorientation).

The flight robots tumble by actuated flywheels (ESDP system 2), so a tumble is
commandable, not only random: the filter can order a robot to slew to a chosen
heading and burn. The maneuver model (to be calibrated with firmware access):

  coast for reorient_s        flywheels slew the body; thruster off
  burn for burn_s             thrust along the commanded heading, which is
                              reached only to within cone_deg
  then coast

Reachable ball for the maneuver: the coast ball until reorient_s, then the
burn displacement along the commanded direction, with the radius grown by that
displacement times sin(cone_deg). The commanded direction is away from the
nearest estimated robot.

Decisions extend Filter P with a third action per robot (0 coast, 1 burn along
own heading, 2 evade). Requested burns are granted exactly as in Filter P; in
the priority-ordered recovery step an endangered robot may now also evade, and
takes whichever acceptable action improves its own worst margin most. Only the
issue is committed: during the slew the robot truly coasts (so the fallback
model stays valid), and the post-slew burn is re-filtered as a normal request
along the new heading.
"""

import numpy as np

from priority_filter import PriorityFilter


class EvadeFilter(PriorityFilter):
    name = "fleet_evade"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, tol=0.01,
                 reorient_s=1.0, cone_deg=30.0, burn_s=0.5):
        super().__init__(bounds, n, arena, radius, restitution, tol)
        self.reorient_s, self.cone_deg, self.burn_s = reorient_s, cone_deg, burn_s
        self.stats["evades"] = 0
        self._evade_now = {}

    def evade_ball(self, p, v, rho, nu, direction):
        b, t = self.b, self.t
        D = 0.5 * b.a_drag * t ** 2
        tb = np.clip(t - self.reorient_s, 0.0, self.burn_s)
        Te = b.a_max * (0.5 * tb ** 2 + self.burn_s * np.maximum(t - self.reorient_s - self.burn_s, 0.0))
        c = p[None, :] + np.outer(t, v) + np.outer(Te, direction)
        R = rho + nu * t + D + Te * np.sin(np.radians(self.cone_deg))
        lo, hi = self.radius, self.arena - self.radius
        gap = np.min(np.minimum(c - lo, hi - c), axis=1) - R
        hit = np.flatnonzero(gap <= 0)
        if len(hit):
            k = hit[0]
            speed = np.linalg.norm(v) + nu + b.a_max * self.burn_s
            c[k:] = np.clip(c[k], lo, hi)
            R[k:] = R[k] + self.e * speed * (t[k:] - t[k])
        return c, R

    def prepare(self, s, est):
        super().prepare(s, est)
        n, p = self.n, est["p"]
        self.evade_dirs = np.zeros((n, 3))
        self.balls2 = []
        for i in range(n):
            d = np.linalg.norm(p - p[i], axis=1)
            d[i] = np.inf
            away = p[i] - p[int(np.argmin(d))] if n > 1 else np.array([1.0, 0, 0])
            away = away / (np.linalg.norm(away) + 1e-12)
            self.evade_dirs[i] = away
            self.balls2.append(self.evade_ball(p[i], est["v"][i], est["rho"][i], est["nu"][i], away))

    def decide(self, s, requested, in_run):
        from itertools import combinations
        n = self.n
        balls = (self.balls0, self.balls1, self.balls2)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        H = {}
        for i, j in pairs:
            for ai in (0, 1, 2):
                for aj in (0, 1, 2):
                    H[i, j, ai, aj] = self.pair_h(balls[ai][i], balls[aj][j])
        pm = lambda a: {(i, j): H[i, j, a[i], a[j]] for i, j in pairs}  # noqa: E731
        F = pm([0] * n)
        if any(v <= 0 for v in F.values()):
            self.stats["fallback_uncertified"] += 1
            self.stats["no_safe_action"] += 1

        def acceptable(a):
            m = pm(a)
            return all(m[p] > 0 or m[p] >= F[p] - 1e-9 for p in pairs), m

        # 1) largest acceptable subset of the requested burns (as Filter P)
        R = [i for i in range(n) if requested[i] and in_run[i]]
        a = [0] * n
        for k in range(len(R), -1, -1):
            found = None
            for sub in combinations(R, k):
                trial = [0] * n
                for i in sub:
                    trial[i] = 1
                ok, m = acceptable(trial)
                if ok and (found is None or min(m.values(), default=np.inf) > found[1]):
                    found = (trial, min(m.values(), default=np.inf))
            if found is not None:
                a = found[0]
                break

        # 2) priority-ordered recovery: a burn along the heading, or an evade
        current = pm(a)
        own = lambda i, m: min((m[p] for p in pairs if i in p), default=np.inf)  # noqa: E731
        can_evade = (s.mode == 0) | (s.mode == 1)  # not already evading, not coasting by command
        endangered = sorted({i for p in pairs if F[p] <= 0 for i in p}, key=lambda r: own(r, current))
        for i in endangered:
            if a[i]:
                continue
            best = None
            for act in ([1] if in_run[i] else []) + ([2] if can_evade[i] else []):
                trial = list(a)
                trial[i] = act
                ok, m = acceptable(trial)
                if ok and own(i, m) > own(i, current) + self.tol and (best is None or own(i, m) > best[1]):
                    best = (act, own(i, m), trial, m)
            if best is not None:
                act, _, a, current = best
                self.stats["recovery_burns"] += 1
                if act == 2:
                    self.stats["evades"] += 1
                    self._evade_now[i] = self.evade_dirs[i]

        plan = np.array([x == 1 for x in a], bool)
        for i, x in enumerate(a):
            if x:
                cert = all(current[p] > 0 for p in pairs if i in p)
                self.burns.append((s.t, int(i), "certified" if cert else "best_effort"))
        return plan, plan & ~requested

    def __call__(self, sim, s):
        self._evade_now = {}
        out = dict(super().__call__(sim, s))
        if self._evade_now:
            cmd = np.full((self.n, 3), np.nan)
            for i, d in self._evade_now.items():
                cmd[i] = d
            out["command_evade"] = cmd
        return out
