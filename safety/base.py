"""Shared filter loop: estimation, ODD monitor, least-restrictive decisions, logging.

Subclasses provide `prepare(state, est)` (per-step precomputation) and
`barrier(i, thrust_i, plan)`: the smallest safety margin (m) over robot i's
pairs if i thrusts or coasts for the next control period while the other
robots follow `plan`. Positive = certified safe over the horizon.

Decisions each control period:
  - requested thrust is allowed if certified (barrier > 0) or if it is no worse
    than coasting (denying a helpful burn would only hurt);
  - if coasting already fails the barrier and a burn along the robot's known
    heading improves it, the burn is forced (run resistance 0).
Every granted burn is logged as certified or best-effort, so each failure-set
entry can be traced to its cause.
"""

import numpy as np

from common import Bounds, VelocityEstimator, robot_uncertainty


class SafetyFilter:
    name = "base"

    def __init__(self, bounds: Bounds, n, arena=(2.0, 2.0, 2.0), radius=0.0451, best_effort=True):
        self.b = bounds
        self.best_effort = best_effort  # False: only certified burns, never forced
        self.n = n
        self.vel = VelocityEstimator(n)
        self.arena = np.array(arena, float)
        self.radius = radius
        self.next_t = 0.0
        self.allowed = np.ones(n, bool)
        self.forced = np.zeros(n, bool)
        self.burns = []  # (t, robot, "certified" | "best_effort")
        self.stats = {"steps": 0, "requests": 0, "denied": 0, "forced": 0, "odd_exits": 0,
                      "speed_exits": 0, "workspace_exits": 0, "no_safe_action": 0}
        self._odd_active = False
        self._odd_cause = None
        self._ws_count = np.zeros(n, int)

    # ------------------------------------------------------------ estimation
    def estimate(self, s):
        b, n = self.b, self.n
        vel = [self.vel.velocity(i) for i in range(n)]
        v_hat = np.array([v for v, _ in vel])
        ok_v = np.array([ok for _, ok in vel])
        speed = np.linalg.norm(v_hat, axis=1)
        rho = np.array([robot_uncertainty(b, s.tier[i], s.since_seen[i], speed[i]) for i in range(n)])
        p_now = s.p_hat + v_hat * s.since_seen[:, None]
        wall_gap = np.min(np.minimum(p_now - self.radius, self.arena - self.radius - p_now), axis=1) - rho
        near = wall_gap < b.near_net_m
        # near the net (possibly mid-bounce) or no estimate yet: speed known, direction not
        v_use = np.where((ok_v & ~near)[:, None], v_hat, 0.0)
        nu = np.where(ok_v & ~near, b.nu, np.where(ok_v, speed + b.nu, b.v_max))
        return {"p": p_now, "v": v_use, "rho": rho, "nu": nu, "speed": speed, "wall_gap": wall_gap,
                "heading": s.heading}

    # ------------------------------------------------------------ interface
    def prepare(self, s, est):
        raise NotImplementedError

    def barrier(self, i, thrust_i, plan):
        raise NotImplementedError

    # ------------------------------------------------------------ main loop
    def __call__(self, sim, s):
        b, n = self.b, self.n
        self.vel.update(s.t, s.p_hat, s.since_seen == 0)
        requested = (s.mode == 0) & s.firing
        if s.t + 1e-9 < self.next_t:  # hold the decision for the control period
            return {"thrust_allowed": self.allowed | self.forced, "force_thrust": self.forced}
        self.next_t = s.t + b.dt_ctrl
        self.stats["steps"] += 1
        self.stats["requests"] += int(requested.sum())

        est = self.estimate(s)
        # ODD monitor: a robot unseen longer than T_max, or faster than the model's
        # speed bound (allowing nu of estimate error), voids the assumptions -> all coast.
        blind = np.any(s.since_seen > b.T_max)
        fast = np.any(est["speed"] > b.v_max + b.nu)
        # workspace: a robot seen outside the net box by more than the net can stretch
        # is outside the modelled arena (the p01 escape), so the box model is void
        outside = False
        if b.workspace_margin_m is not None:
            exc = np.maximum(s.p_hat - self.arena, -s.p_hat).max(axis=1)
            fresh = s.since_seen == 0
            self._ws_count = np.where(fresh & (exc > b.workspace_margin_m), self._ws_count + 1,
                                      np.where(fresh, 0, self._ws_count))
            outside = bool(np.any(self._ws_count >= b.workspace_persist_fixes))
        if blind or fast or outside:
            self._odd_cause = "blind" if blind else ("speed" if fast else "workspace")
            if not self._odd_active:
                self.stats["odd_exits"] += 1
                if fast and not blind:
                    self.stats["speed_exits"] += 1
                if outside and not (blind or fast):
                    self.stats["workspace_exits"] += 1
            self._odd_active = True
            self.allowed, self.forced = ~requested, np.zeros(n, bool)
            self.stats["denied"] += int(requested.sum())
            return {"thrust_allowed": self.allowed, "force_thrust": self.forced}
        self._odd_active = False

        self.prepare(s, est)
        plan, force = self.decide(s, requested, s.mode == 0)
        self.stats["denied"] += int((requested & ~plan).sum())
        self.stats["forced"] += int(force.sum())
        self.allowed, self.forced = plan | ~requested, force
        return {"thrust_allowed": self.allowed | force, "force_thrust": force}

    def decide(self, s, requested, in_run):
        """Greedy per-robot decisions (pairwise barriers). Returns (plan, force)."""
        n = self.n
        plan = np.zeros(n, bool)
        force = np.zeros(n, bool)
        for i in np.argsort(-requested.astype(int), kind="stable"):
            if not in_run[i]:
                continue
            h0, h1 = self.barrier(i, False, plan), self.barrier(i, True, plan)
            if h0 <= 0:
                self.stats["no_safe_action"] += 1
            if requested[i]:
                plan[i] = h1 > 0 or (self.best_effort and h1 >= h0)
            elif self.best_effort and h0 <= 0 and h1 > h0 + 0.01:
                plan[i] = force[i] = True
            if plan[i]:
                self.burns.append((s.t, int(i), "certified" if h1 > 0 else "best_effort"))
        return plan, force

    # ------------------------------------------------------------ attribution
    def attribute(self, t_entry, pair, horizon):
        """Cause of a failure-set entry: certified burn, best-effort burn, or coasting only."""
        recent = [k for (t, r, k) in self.burns if r in pair and 0 <= t_entry - t <= horizon]
        if "certified" in recent:
            return "certified"
        if recent:
            return "best_effort"
        return "coast_only"
