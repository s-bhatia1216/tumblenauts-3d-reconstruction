"""Filter F: fleet-level predictive safety monitor.

Pairwise filters that decide robot by robot can certify each pair while the
fleet as a whole has no safe joint action, and their greedy order can trade one
crash for another ("trolley" situations). This monitor decides the whole
fleet's joint action at once, using the same reachable-set rollouts as Filter A
(coast_filter.py): every robot's ball over the horizon, with and without a burn
along its known heading for the next control period.

For a joint action a (which robots fire for the next 0.1 s), the fleet margin
is the smallest pair margin over ALL pairs:

    m(a) = min over pairs (i, j) of  h_ij(a_i, a_j)

where h_ij is the worst-case clearance over the horizon if the pair follows a
and then coasts (the fallback). Each control period:

  1. If the requested action is certified (m > 0), accept it. This also
     certifies that the fallback (everyone coasts) stays safe afterwards,
     which is the recursive-feasibility condition.
  2. Otherwise choose the certified joint action closest to the request
     (fewest changes, then fewest forced burns, then largest margin).
  3. If no joint action is certified, the fallback itself is unsafe. Choose
     the action that maximises m(a): the least-bad outcome for the whole
     fleet, instead of whatever a greedy order happens to produce.

Joint actions are enumerated exhaustively (2^k for the k robots in a run
phase); with up to 6 robots that is at most 64 candidates per step.
"""

from itertools import product

import numpy as np

from coast_filter import CoastFilter


class FleetFilter(CoastFilter):
    name = "fleet_monitor"

    def __init__(self, bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, restitution=0.5, best_effort=True):
        super().__init__(bounds, n, arena, radius, restitution, best_effort)
        self.stats.update({"fallback_uncertified": 0, "request_rejected": 0})

    def decide(self, s, requested, in_run):
        n = self.n
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        # pair margins for every combination of the two robots' burns
        H = {}
        for i, j in pairs:
            for ti in (0, 1):
                for tj in (0, 1):
                    H[i, j, ti, tj] = self.pair_h(self.balls1[i] if ti else self.balls0[i],
                                                  self.balls1[j] if tj else self.balls0[j])

        def margin(a):
            return min((H[i, j, a[i], a[j]] for i, j in pairs), default=np.inf)

        movable = [i for i in range(n) if in_run[i]]
        req = tuple(int(requested[i] and in_run[i]) for i in range(n))
        best_cert, best_any = None, None
        for bits in product((0, 1), repeat=len(movable)):
            a = [0] * n
            for i, b in zip(movable, bits):
                a[i] = b
            a = tuple(a)
            if not self.best_effort and any(a[i] and not requested[i] for i in range(n)):
                continue  # strict mode: never force a burn
            m = margin(a)
            changes = sum(a[i] != req[i] for i in range(n))
            forced = sum(a[i] and not requested[i] for i in range(n))
            if m > 0:
                key = (changes, forced, -m)
                if best_cert is None or key < best_cert[0]:
                    best_cert = (key, a, m)
            key_any = (-m, changes)
            if best_any is None or key_any < best_any[0]:
                best_any = (key_any, a, m)

        if margin(tuple([0] * n)) <= 0:
            self.stats["fallback_uncertified"] += 1
            self.stats["no_safe_action"] += 1
        if margin(req) <= 0:
            self.stats["request_rejected"] += 1
        if best_cert is not None:
            _, a, m = best_cert
            kind = "certified"
        elif self.best_effort:
            _, a, m = best_any
            kind = "best_effort"
        else:
            a, kind = tuple([0] * n), "best_effort"
        plan = np.array(a, bool)
        force = plan & ~requested
        for i in np.flatnonzero(plan):
            self.burns.append((s.t, int(i), kind))
        return plan, force
