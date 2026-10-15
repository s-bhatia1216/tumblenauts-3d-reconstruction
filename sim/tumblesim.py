"""Run-and-tumble swarm simulator with a camera sensor model.

Robots are rigid cylinders approximated as spheres of the enclosure radius. Each
robot cycles through modes:
    RUN     thruster on along its heading (fires with probability run_resistance)
    TUMBLE  thruster off, heading re-randomized when the tumble ends
    COAST   thruster off (commanded by a policy, e.g. a safety filter)
Two dynamics regimes:
    "microgravity"  3D, free-floating, quadratic air drag
    "arena"         robots hang on strings; horizontal pendulum restoring force
                    with the measured period and damping (motion/fit_pendulum.py),
                    height fixed per robot
The net walls bounce a robot back with a restitution factor and an uncertain
outgoing direction. Robot-robot contact is recorded as a failure, then resolved
as an inelastic collision so the episode can continue.

Sensor model: each robot alternates between seen and unseen intervals sampled
from measured camera blind spots (motion/blind_spots.py). While seen, the
estimate is the true position plus Gaussian tracking error; while unseen, the
last estimate is held and time-since-seen grows.

Parameters marked PLACEHOLDER are not measured yet (run speed, thrust, run and
tumble durations, mass, restitution). Replace them with Sneha's numbers or
fits from the ZeroG flight.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

RUN, TUMBLE, COAST = 0, 1, 2
MODE_NAMES = {RUN: "run", TUMBLE: "tumble", COAST: "coast"}


@dataclass
class Config:
    regime: str = "microgravity"            # "microgravity" or "arena"
    n_robots: int = 3
    arena_m: tuple = (2.0, 2.0, 2.0)        # box size (x, y, z); arena regime uses x, y
    radius_m: float = 0.0451                # measured enclosure diameter 90.2 mm
    d_min_m: float = 0.0902 + 0.05          # robot-robot failure distance: diameter + margin
    dt: float = 1 / 240
    # --- PLACEHOLDER actuation/dynamics (replace with measured values) ---
    mass_kg: float = 0.2
    thrust_n: float = 0.01                  # thrust while running
    drag_coeff: float = 0.03                # quadratic drag, 0.5*rho*Cd*A/m  [1/m]
    run_mean_s: float = 3.0                 # run durations ~ exponential
    tumble_mean_s: float = 0.5
    run_resistance: float = 1.0             # probability the thruster fires during a run
    wall_restitution: float = 0.5
    wall_scatter_deg: float = 60.0          # outgoing direction uncertainty at the net
    robot_restitution: float = 0.5
    # --- arena regime (measured: motion/pendulum_fit_*.json) ---
    pendulum_period_s: tuple = (2.387, 2.156, 1.911)
    pendulum_zeta: tuple = (0.002, 0.002, 0.003)
    hang_height_m: tuple = (1.0, 1.0, 1.0)  # PLACEHOLDER until 3D tracks exist
    initial_swing_m: float = 0.15           # max starting displacement from rest (hand push); PLACEHOLDER
    # --- sensing ---
    tracking_sigma_m: float = 0.02          # per-axis tracking error (PLACEHOLDER until calibration)
    blind_spots_json: str = ""              # measured blind spots; empty = always seen
    seed: int = 0


@dataclass
class State:
    t: float
    p: np.ndarray            # (N, 3) true positions
    v: np.ndarray            # (N, 3) true velocities
    heading: np.ndarray      # (N, 3) unit thrust directions
    mode: np.ndarray         # (N,) RUN / TUMBLE / COAST
    mode_left: np.ndarray    # (N,) seconds left in the current run/tumble
    firing: np.ndarray       # (N,) thruster actually firing this run
    p_hat: np.ndarray        # (N, 3) estimated positions
    v_hat: np.ndarray        # (N, 3) estimated velocities
    since_seen: np.ndarray   # (N,) seconds since last camera fix
    seen: np.ndarray         # (N,) bool, seen this step
    vis_left: np.ndarray     # (N,) seconds left in the current seen/unseen interval


class SensorModel:
    """Alternating seen / unseen intervals drawn from measured blind spots."""

    def __init__(self, cfg, rng):
        self.rng = rng
        self.gaps, self.runs = [], []
        if cfg.blind_spots_json:
            data = json.loads(Path(cfg.blind_spots_json).read_text())["robots"]
            robots = list(data.values())
            for i in range(cfg.n_robots):
                r = robots[i % len(robots)]
                self.gaps.append(np.array(r["blind_spot_s"]["samples"]))
                self.runs.append(np.array(r["visible_run_s"]["samples"]))

    def draw(self, i, seen):
        if not self.gaps:
            return np.inf
        pool = self.runs[i] if seen else self.gaps[i]
        return float(self.rng.choice(pool))


def random_unit(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


class Simulator:
    def __init__(self, cfg: Config, policy=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.sensor = SensorModel(cfg, self.rng)
        self.policy = policy  # f(sim, state) -> dict(thrust_allowed=(N,) bool, force_tumble=(N,) bool)
        n = cfg.n_robots
        if cfg.regime == "arena":
            self.omega0 = 2 * np.pi / np.resize(np.array(cfg.pendulum_period_s), n)
            self.zeta = np.resize(np.array(cfg.pendulum_zeta), n)
            self.hang_z = np.resize(np.array(cfg.hang_height_m), n)
        self.events = []  # (t, kind, detail)
        self.inside = set()   # robot pairs currently closer than d_min
        self.touching = set()  # robot pairs currently in contact
        self.state = self._initial_state()

    # ------------------------------------------------------------------ setup
    def _initial_state(self):
        c, n, rng = self.cfg, self.cfg.n_robots, self.rng
        box = np.array(c.arena_m)
        lo, hi = np.full(3, c.radius_m * 2), box - c.radius_m * 2
        p = np.zeros((n, 3))
        for i in range(n):  # rejection-sample non-overlapping starts
            for _ in range(1000):
                q = rng.uniform(lo, hi)
                if all(np.linalg.norm(q - p[j]) > 3 * c.d_min_m for j in range(i)):
                    break
            p[i] = q
        if c.regime == "arena":
            p[:, 2] = self.hang_z
            self.anchor = p.copy()  # rest positions under each string
            for _ in range(1000):  # start mid-swing, amplitude <= initial_swing_m, no overlaps
                ang = rng.uniform(0, 2 * np.pi, n)
                amp = rng.uniform(0, c.initial_swing_m, n)
                q = self.anchor.copy()
                q[:, 0] += amp * np.cos(ang)
                q[:, 1] += amp * np.sin(ang)
                if all(np.linalg.norm(q[i] - q[j]) > c.d_min_m for i in range(n) for j in range(i + 1, n)):
                    break
            p = q
        heading = random_unit(rng, n)
        if c.regime == "arena":
            heading[:, 2] = 0
            heading /= np.linalg.norm(heading, axis=1, keepdims=True)
        st = State(t=0.0, p=p, v=np.zeros((n, 3)), heading=heading,
                   mode=np.full(n, RUN), mode_left=rng.exponential(c.run_mean_s, n),
                   firing=rng.random(n) < c.run_resistance,
                   p_hat=p.copy(), v_hat=np.zeros((n, 3)), since_seen=np.zeros(n),
                   seen=np.ones(n, bool), vis_left=np.array([self.sensor.draw(i, True) for i in range(n)]))
        return st

    # --------------------------------------------------------------- stepping
    def step(self):
        c, s, rng, n = self.cfg, self.state, self.rng, self.cfg.n_robots
        cmd = self.policy(self, s) if self.policy else {}
        allowed = cmd.get("thrust_allowed", np.ones(n, bool))
        force_tumble = cmd.get("force_tumble", np.zeros(n, bool))

        # mode transitions
        s.mode_left -= c.dt
        for i in range(n):
            if force_tumble[i] and s.mode[i] != TUMBLE:
                s.mode[i], s.mode_left[i] = TUMBLE, rng.exponential(c.tumble_mean_s)
            elif s.mode[i] == RUN and s.mode_left[i] <= 0:
                s.mode[i], s.mode_left[i] = TUMBLE, rng.exponential(c.tumble_mean_s)
            elif s.mode[i] in (TUMBLE, COAST) and s.mode_left[i] <= 0:
                h = random_unit(rng, 1)[0]
                if c.regime == "arena":
                    h[2] = 0
                    h /= np.linalg.norm(h)
                s.heading[i] = h
                s.mode[i], s.mode_left[i] = RUN, rng.exponential(c.run_mean_s)
                s.firing[i] = rng.random() < c.run_resistance

        thrusting = (s.mode == RUN) & s.firing & allowed
        a = np.where(thrusting[:, None], s.heading * (c.thrust_n / c.mass_kg), 0.0)
        speed = np.linalg.norm(s.v, axis=1, keepdims=True)
        a -= c.drag_coeff * speed * s.v
        if c.regime == "arena":
            d = s.p - self.anchor
            a[:, :2] += -(self.omega0[:, None] ** 2) * d[:, :2] - 2 * (self.zeta * self.omega0)[:, None] * s.v[:, :2]
            a[:, 2] = 0
        s.v += a * c.dt  # semi-implicit Euler
        if c.regime == "arena":
            s.v[:, 2] = 0
        s.p += s.v * c.dt
        self._walls()
        self._contacts()
        self._sense()
        s.t += c.dt

    def _walls(self):
        c, s, rng = self.cfg, self.state, self.rng
        box = np.array(c.arena_m)
        dims = 2 if c.regime == "arena" else 3
        for i in range(c.n_robots):
            for k in range(dims):
                lo, hi = c.radius_m, box[k] - c.radius_m
                if s.p[i, k] < lo or s.p[i, k] > hi:
                    inward = 1.0 if s.p[i, k] < lo else -1.0
                    s.p[i, k] = np.clip(s.p[i, k], lo, hi)
                    spd = np.linalg.norm(s.v[i]) * c.wall_restitution
                    # outgoing direction: mirror, then scatter within a cone
                    out = s.v[i].copy()
                    out[k] = abs(out[k]) * inward
                    out = out / (np.linalg.norm(out) + 1e-12)
                    out = self._scatter(out, np.radians(c.wall_scatter_deg), k, inward, dims)
                    s.v[i] = out * spd
                    self.events.append((s.t, "wall", i))

    def _scatter(self, u, max_angle, k, inward, dims):
        for _ in range(20):
            w = u + np.tan(max_angle) * self.rng.uniform(-1, 1, 3)
            if dims == 2:
                w[2] = 0
            if w[k] * inward > 0:
                return w / np.linalg.norm(w)
        return u

    def _contacts(self):
        c, s = self.cfg, self.state
        for i in range(c.n_robots):
            for j in range(i + 1, c.n_robots):
                d = s.p[j] - s.p[i]
                dist = np.linalg.norm(d)
                if dist < c.d_min_m and (i, j) not in self.inside:
                    self.inside.add((i, j))
                    self.events.append((s.t, "near", (i, j)))  # entered the d_min failure set
                elif dist >= c.d_min_m:
                    self.inside.discard((i, j))
                if dist >= 2 * c.radius_m * 1.05:
                    self.touching.discard((i, j))
                if dist < 2 * c.radius_m:  # physical contact: inelastic bounce
                    if (i, j) not in self.touching:
                        self.touching.add((i, j))
                        self.events.append((s.t, "contact", (i, j)))
                    nrm = d / (dist + 1e-12)
                    rel = np.dot(s.v[j] - s.v[i], nrm)
                    if rel < 0:
                        jimp = -(1 + c.robot_restitution) * rel / 2
                        s.v[i] -= jimp * nrm
                        s.v[j] += jimp * nrm
                    overlap = 2 * c.radius_m - dist
                    s.p[i] -= nrm * overlap / 2
                    s.p[j] += nrm * overlap / 2

    def _sense(self):
        c, s, rng = self.cfg, self.state, self.rng
        s.vis_left -= c.dt
        for i in range(c.n_robots):
            if s.vis_left[i] <= 0:
                s.seen[i] = not s.seen[i]
                s.vis_left[i] = self.sensor.draw(i, s.seen[i])
            if s.seen[i]:
                meas = s.p[i] + rng.normal(0, c.tracking_sigma_m, 3)
                if s.since_seen[i] < 0.5:  # smoothed velocity from consecutive fixes
                    v_new = (meas - s.p_hat[i]) / max(s.since_seen[i] + c.dt, c.dt)
                    s.v_hat[i] = 0.9 * s.v_hat[i] + 0.1 * v_new
                s.p_hat[i] = meas
                s.since_seen[i] = 0.0
            else:
                s.since_seen[i] += c.dt

    # ---------------------------------------------------------------- running
    def run(self, seconds, log_every=1):
        n_steps = int(round(seconds / self.cfg.dt))
        log = {k: [] for k in ("t", "p", "v", "mode", "p_hat", "since_seen", "seen", "min_dist")}
        for k in range(n_steps):
            self.step()
            if k % log_every == 0:
                s = self.state
                log["t"].append(s.t)
                log["p"].append(s.p.copy())
                log["v"].append(s.v.copy())
                log["mode"].append(s.mode.copy())
                log["p_hat"].append(s.p_hat.copy())
                log["since_seen"].append(s.since_seen.copy())
                log["seen"].append(s.seen.copy())
                dmin = min((np.linalg.norm(s.p[i] - s.p[j]) for i in range(len(s.p))
                            for j in range(i + 1, len(s.p))), default=np.inf)
                log["min_dist"].append(dmin)
        return {k: np.array(v) for k, v in log.items()}

    def summary(self):
        kinds = [e[1] for e in self.events]
        return {"t_end": self.state.t, "d_min_entries": kinds.count("near"),
                "contacts": kinds.count("contact"), "wall_hits": kinds.count("wall")}
