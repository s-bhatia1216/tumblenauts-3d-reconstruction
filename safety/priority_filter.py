"""Filter P: fleet monitor with a pairwise no-harm rule and priority-ordered recovery.

Uses the same reachable-set rollouts as Filter A (coast_filter.py). For a joint
action a (which robots fire for the next 0.1 s), each pair p has a worst-case
margin m_p(a) over the horizon if it follows a and then coasts. F_p = m_p(all
coast) is the fallback margin.

A joint action is ACCEPTABLE if every pair either stays certified or is no
worse than under the fallback:

    for all pairs p:  m_p(a) > 0   or   m_p(a) >= F_p

So certified pairs stay certified, pairs already in trouble are not made
worse, and a robot far from any trouble keeps thrusting even when two other
robots are in a no-safe-action state. (Requiring every pair to be certified,
as Filter F's strict mode does, freezes the whole fleet whenever any single
pair is in trouble.)

Each control period:
  1. Grant the largest acceptable subset of the requested burns (exhaustive
     over subsets; at most 64 for 6 robots).
  2. Priority-ordered recovery, in the spirit of Sequential Trajectory
     Planning (Chen et al.) and "Who Plays First?" (Hu et al.): robots in a
     pair with F_p <= 0 are ranked by their worst margin (most endangered
     first). In that order, a robot in a run phase may add a burn along its
     known heading if the joint action stays acceptable and its own worst
     margin improves by more than a tolerance. Later robots decide with the
     earlier choices fixed.
A burn is logged as certified if every pair the robot belongs to stays above
zero, otherwise as best-effort.
"""

from itertools import combinations

import numpy as np

from coast_filter import CoastFilter


class PriorityFilter(CoastFilter):
    name = "fleet_priority"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, tol=0.01):
        super().__init__(bounds, n, arena, radius, restitution, best_effort=True)
        self.tol = tol
        self.stats.update({"recovery_burns": 0, "fallback_uncertified": 0})

    def decide(self, s, requested, in_run):
        n = self.n
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        H = {}
        for i, j in pairs:
            for ti in (0, 1):
                for tj in (0, 1):
                    H[i, j, ti, tj] = self.pair_h(self.balls1[i] if ti else self.balls0[i],
                                                  self.balls1[j] if tj else self.balls0[j])
        pm = lambda a: {(i, j): H[i, j, a[i], a[j]] for i, j in pairs}  # noqa: E731
        F = pm([0] * n)
        if any(v <= 0 for v in F.values()):
            self.stats["fallback_uncertified"] += 1
            self.stats["no_safe_action"] += 1

        def acceptable(a):
            m = pm(a)
            return all(m[p] > 0 or m[p] >= F[p] - 1e-9 for p in pairs), m

        # 1) largest acceptable subset of the requested burns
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

        # 2) priority-ordered recovery for robots in pairs that are already in trouble
        current = pm(a)
        own = lambda i, m: min((m[p] for p in pairs if i in p), default=np.inf)  # noqa: E731
        endangered = sorted({i for p in pairs if F[p] <= 0 for i in p}, key=lambda r: own(r, current))
        for i in endangered:
            if a[i] or not in_run[i]:
                continue
            trial = list(a)
            trial[i] = 1
            ok, m = acceptable(trial)
            if ok and own(i, m) > own(i, current) + self.tol:
                a, current = trial, m
                self.stats["recovery_burns"] += 1

        plan = np.array(a, bool)
        for i in np.flatnonzero(plan):
            cert = all(current[p] > 0 for p in pairs if i in p)
            self.burns.append((s.t, int(i), "certified" if cert else "best_effort"))
        return plan, plan & ~requested
