"""Filter E: Filter P plus a commanded evasive tumble (flywheel reorientation).

The flight robots tumble by actuated flywheels (ESDP system 2), so a tumble is
commandable, not only random: the filter can order a robot to slew to a chosen
heading and burn. The maneuver model (to be calibrated with firmware access):

  coast for reorient_s        flywheels slew the body; thruster off
  burn for burn_s             thrust along the commanded heading, which is
                              reached only to within cone_deg
  then coast

Reachable ball for the maneuver (v2, 2026-12-06): the robot's COAST ball,
with its wall logic, plus the burn displacement superposed on the centre and
displacement x sin(cone_deg) added to the radius. The displacement uses the
robot's own measured thrust (a lower bound on what the burn delivers), not
the fleet maximum that bounds the adversarial growth terms. Superposition is
the same model as the flight counterfactual (replay_evade.py) and is exact
without walls; across a net bounce it is approximate (the burn's velocity is
partly reversed), which the isotropic post-bounce growth of the coast ball
already pads. The commanded direction is away from the nearest estimated
robot.

Decisions extend Filter P with a third action per robot (0 coast, 1 burn
along own heading, 2 evade). Requested burns are granted exactly as in Filter
P. The recovery step differs from P in two ways, both from the real p07
contact (docs/multicam_p01_plan.md, 2026-12-05):

  * evader choice by counterfactual gain: every (endangered robot, action)
    is scored by how much it raises that robot's worst FUTURE margin, over
    the part of the horizon the action can influence (t >= dt_ctrl for a
    burn, t >= reorient_s for an evade); the largest gain is taken first,
    then the rest re-scored with it fixed. Filter P's rule (most endangered
    robot first, each taking its own best action) picks the robot with the
    worst margin, which on p07 was the fast one that no burn could help.
  * the gain is judged on the future window, not on the full-horizon minimum.
    The full-horizon minimum is pinned at t = 0 whenever the present
    uncertainty (a low-trust fix inflates the ball to 22 cm) already puts the
    pair inside d_min, and no action changes t = 0, so the old rule never
    commanded anything from a low-trust fix. That is what delayed the p07
    command until Wakanda's fix became trusted.

Only the issue is committed: during the slew the robot truly coasts (so the
fallback model stays valid), and the post-slew burn is re-filtered as a
normal request along the new heading. burn_s defaults to 1.0 s: at 9 mN a
0.5 s burn is 0.03 m/s of delta-v, which cannot move a robot out of the way
in the lead time the cameras give; 2.0 s makes the evader fast enough to
raise contact speeds and entries with third robots (dense: 0.24 vs 0.04
entries/episode at 1.0 s), and 1.0 s clears the real p07 contact from the
v2 command time (safety/out_v2, 2026-12-07).
"""

import numpy as np

from priority_filter import PriorityFilter

MASS_KG = 0.16


class EvadeFilter(PriorityFilter):
    name = "fleet_evade"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, tol=0.01,
                 reorient_s=1.0, cone_deg=30.0, burn_s=1.0, thrust_n=None, mass_kg=MASS_KG):
        super().__init__(bounds, n, arena, radius, restitution, tol)
        self.reorient_s, self.cone_deg, self.burn_s = reorient_s, cone_deg, burn_s
        # per-robot burn acceleration for the evade: measured thrust when known
        # (0 for a drifter), otherwise the fleet bound
        if thrust_n is None:
            self.a_burn = np.full(n, bounds.a_max)
        else:
            self.a_burn = np.resize(np.array(thrust_n, float), n) / mass_kg
        self.stats["evades"] = 0
        self._evade_now = {}
        self._evade_until = np.full(n, -np.inf)   # a commanded maneuver is not re-issued mid-way
        self._k_burn = int(np.searchsorted(self.t, bounds.dt_ctrl - 1e-9))
        self._k_evade = int(np.searchsorted(self.t, reorient_s - 1e-9))

    def evade_ball(self, i, coast_ball, direction):
        c0, R0 = coast_ball[0], coast_ball[1]
        t = self.t
        tb = np.clip(t - self.reorient_s, 0.0, self.burn_s)
        Te = self.a_burn[i] * (0.5 * tb ** 2 + self.burn_s * np.maximum(t - self.reorient_s - self.burn_s, 0.0))
        lo, hi = self.radius, self.arena - self.radius
        shift = np.outer(Te, direction)
        c = np.clip(c0 + shift, lo, hi)
        R = R0 + Te * np.sin(np.radians(self.cone_deg))
        if len(coast_ball) == 4:  # capsule-and-ball: the drag segment moves with the burn displacement
            return c, R, np.clip(coast_ball[2] + shift, lo, hi), coast_ball[3] + Te * np.sin(np.radians(self.cone_deg))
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
            self.balls2.append(self.evade_ball(i, self.balls0[i], away))

    def decide(self, s, requested, in_run):
        from itertools import combinations
        n = self.n
        balls = (self.balls0, self.balls1, self.balls2)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        C = {}   # margin curves over the horizon grid
        for i, j in pairs:
            for ai in (0, 1, 2):
                for aj in (0, 1, 2):
                    C[i, j, ai, aj] = self.pair_curve(balls[ai][i], balls[aj][j])
        H = {k: float(v.min()) for k, v in C.items()}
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

        # 2) recovery by counterfactual gain: the (robot, action) that raises the
        #    robot's worst future margin most goes first; repeat with it fixed
        current = pm(a)

        def own_future(i, act_plan, k0):
            return min((float(C[p + (act_plan[p[0]], act_plan[p[1]])][k0:].min())
                        for p in pairs if i in p), default=np.inf)

        # not already evading or coasting by command, and not inside a maneuver this
        # filter issued (slew + burn): re-issuing would restart the slew and cancel the burn
        can_evade = ((s.mode == 0) | (s.mode == 1)) & (s.t >= self._evade_until)
        endangered = {i for p in pairs if F[p] <= 0 for i in p}
        while True:
            best = None
            for i in sorted(endangered):
                if a[i]:
                    continue
                acts = ([1] if in_run[i] else []) + ([2] if can_evade[i] and self.a_burn[i] > 0 else [])
                for act in acts:
                    trial = list(a)
                    trial[i] = act
                    ok, m = acceptable(trial)
                    if not ok:
                        continue
                    k0 = self._k_burn if act == 1 else self._k_evade
                    gain = own_future(i, trial, k0) - own_future(i, a, k0)
                    if gain > self.tol and (best is None or gain > best[0]):
                        best = (gain, i, act, trial, m)
            if best is None:
                break
            _, i, act, a, current = best
            self.stats["recovery_burns"] += 1
            if act == 2:
                self.stats["evades"] += 1
                self._evade_now[i] = self.evade_dirs[i]
                self._evade_until[i] = s.t + self.reorient_s + self.burn_s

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
