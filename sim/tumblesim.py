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

Actuation parameters come from Ramshanker et al., ANTS 2026 (mass, thrust vs
motor command, terminal speed -> drag) and motion/fit_run_tumble.py (run and
tumble durations fitted to the paper's Fig. 4C). Sensing comes from
tracks/error_model.json: two camera tiers with measured robot-robot distance
errors, and measured blind spots.

Flight grounding (VEJ02, 2026-11-20): robot_restitution is now the MEASURED
0.17 speed ratio of the one on-camera contact (motion/vej02_contact.json,
2.8% kinetic energy retained — the robots essentially stick). The paper's
drag is consistent with flight: the measured coasting decay-time lower bound
is 6.9 s (motion/vej02_drag.json) and this drag coefficient implies far
slower decay at observed speeds. Thrust is confirmed in flight: commanded
3.06 mN / 0.16 kg = 0.019 m/s^2 against a measured in-flight burn
acceleration median of 0.016 m/s^2. Run/tumble timing stays the paper fit —
the flight flew ~2 s pulse cycles, not the full cycle
(motion/vej02_run_tumble.json). Still PLACEHOLDER: wall restitution and
scatter (no clean net bounce was captured on the trusted tracks), hang
heights (arena regime only).
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

RUN, TUMBLE, COAST, EVADE = 0, 1, 2, 3
MODE_NAMES = {RUN: "run", TUMBLE: "tumble", COAST: "coast", EVADE: "evade"}


@dataclass
class Config:
    regime: str = "microgravity"            # "microgravity" or "arena"
    n_robots: int = 3
    arena_m: tuple = (2.0, 2.0, 2.0)        # box size (x, y, z); arena regime uses x, y
    radius_m: float = 0.0451                # measured enclosure diameter 90.2 mm
    d_min_m: float = 0.110                  # diameter + 2 cm impact clearance (tracks/error_model.json)
    dt: float = 1 / 240
    # --- actuation (Ramshanker et al. 2026) ---
    mass_kg: float = 0.16                   # paper: 160 g
    thrust_n: float = 0.00306               # paper: 0.060 mN per motor unit; 20% power (51/255) = 3.06 mN
    #     thrust_n may also be a tuple, one value per robot (measured per-unit thrust;
    #     ESDP bench tests give 0.9 to 1.1 gram-force = 8.8 to 10.8 mN). 0 = passive drifter.
    # --- commanded evasive tumble (flywheel reorientation; ASSUMED until firmware tests) ---
    evade_reorient_s: float = 1.0           # time to slew to a commanded heading
    evade_cone_deg: float = 30.0            # heading error after the slew
    evade_burn_s: float = 1.0               # burn length after the slew (0.5 until 2026-12-06; ablation in safety/evade_filter.py)
    thrust_max_n: float = 0.014             # paper: up to 14 mN (worst case for safety bounds)
    drag_coeff: float = 0.0284              # quadratic drag per mass [1/m]: 82 cm/s terminal at 3.06 mN
    run_s: float = 15.0                     # run phase, fitted to paper Fig. 4C (motion/run_tumble_fit.json)
    tumble_s: float = 23.0                  # tumble phase (thruster off, heading randomized)
    run_resistance: float = 0.5             # paper's r: probability the thruster does NOT fire in a run phase
    # --- contacts ---
    wall_restitution: float = 0.5           # PLACEHOLDER: no clean net bounce on the trusted flight tracks
    wall_scatter_deg: float = 60.0          # outgoing direction uncertainty at the net (PLACEHOLDER)
    robot_restitution: float = 0.17         # MEASURED: VEJ02 p07 contact speed ratio (motion/vej02_contact.json)
    # --- arena regime (measured: motion/pendulum_fit_*.json) ---
    pendulum_period_s: tuple = (2.387, 2.156, 1.911)
    pendulum_zeta: tuple = (0.002, 0.002, 0.003)
    hang_height_m: tuple = (1.0, 1.0, 1.0)  # PLACEHOLDER until 3D tracks exist
    initial_swing_m: float = 0.15           # max starting displacement from rest (hand push); PLACEHOLDER
    # --- sensing (tracks/error_model.json) ---
    error_model_json: str = ""              # tiers, error samples, trusted fractions; empty = perfect sensing
    blind_spots_json: str = ""              # measured blind spots (any camera); empty = always seen
    error_scale: float = 1.0                # multiply measured errors (out-of-ODD stress tests)
    blind_scale: float = 1.0                # multiply blind-spot durations (out-of-ODD stress tests)
    unseen_fail_s: float = 0.0              # > 0: a robot unseen longer than this is an "aware" failure event
    # --- onboard cameras (ASSUMED: OV2640 looking along the thrust axis; no onboard footage yet) ---
    camera_fps: float = 59.94               # fixes arrive only on camera frames
    onboard: bool = False
    onboard_fov_deg: float = 66.0
    onboard_range_m: float = 1.0
    onboard_rel_sigma: float = 0.05         # relative-position error as a fraction of range
    # --- falsification ---
    heading_mode: str = "uniform"           # "uniform" (paper) or "adversarial" (aim at nearest robot)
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
    tier: list = None        # (N,) camera tier of the current seen interval
    evade_dir: np.ndarray = None  # (N, 3) commanded evade heading (NaN = none)


class SensorModel:
    """Measured sensing: seen / unseen intervals from blind spots, and per-interval
    camera tier (trusted or low-trust) with that tier's measured error samples."""

    def __init__(self, cfg, rng):
        self.rng, self.cfg = rng, cfg
        self.gaps, self.runs, self.p_trusted = [], [], []
        self.err = {"trusted": np.zeros(1), "low_trust": np.zeros(1)}
        if cfg.blind_spots_json:
            data = json.loads(Path(cfg.blind_spots_json).read_text())["robots"]
            robots = list(data.values())
            for i in range(cfg.n_robots):
                r = robots[i % len(robots)]
                self.gaps.append(np.array(r["blind_spot_s"]["samples"]) * cfg.blind_scale)
                self.runs.append(np.array(r["visible_run_s"]["samples"]))
        if cfg.error_model_json:
            em = json.loads(Path(cfg.error_model_json).read_text())
            self.err = {k: np.array(v) * cfg.error_scale for k, v in em["error_samples_m"].items()}
            self.e_pair = {k: v * cfg.error_scale for k, v in em["failure_set"]["e_pair_m"].items()}
            any_ = list(em["blind_spots"]["any_camera"]["robots"].values())
            tru = list(em["blind_spots"]["trusted_only"]["robots"].values())
            for i in range(cfg.n_robots):
                j = i % len(any_)
                self.p_trusted.append(min(1.0, tru[j]["seen_fraction"] / any_[j]["seen_fraction"]))
        else:
            self.e_pair = {"trusted": 0.0, "low_trust": 0.0}

    def draw(self, i, seen):
        if not self.gaps:
            return np.inf
        pool = self.runs[i] if seen else self.gaps[i]
        return float(self.rng.choice(pool))

    def draw_tier(self, i):
        if not self.p_trusted:
            return "trusted"
        return "trusted" if self.rng.random() < self.p_trusted[i] else "low_trust"

    def noise(self, tier):
        """Position error vector whose robot-robot distance error matches the measured samples."""
        mag = abs(float(self.rng.choice(self.err[tier]))) / np.sqrt(2)
        u = self.rng.normal(size=3)
        return mag * u / np.linalg.norm(u)


def random_unit(rng, n):
    u = rng.normal(size=(n, 3))
    return u / np.linalg.norm(u, axis=1, keepdims=True)


class Simulator:
    def __init__(self, cfg: Config, policy=None):  # policy(sim, state) -> dict(thrust_allowed, force_thrust, force_tumble)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.thrust = np.resize(np.array(cfg.thrust_n, float), cfg.n_robots)  # per-robot; 0 = drifter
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
        self.last_thrusting = np.zeros(cfg.n_robots, bool)
        self.last_thrust_t = np.full(cfg.n_robots, -np.inf)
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
                   mode=np.full(n, RUN), mode_left=rng.uniform(0, c.run_s, n),  # random phase
                   firing=(rng.random(n) > c.run_resistance) & (self.thrust > 0),
                   evade_dir=np.full((n, 3), np.nan),
                   p_hat=p.copy(), v_hat=np.zeros((n, 3)), since_seen=np.zeros(n),
                   seen=np.ones(n, bool), vis_left=np.array([self.sensor.draw(i, True) for i in range(n)]),
                   tier=[self.sensor.draw_tier(i) for i in range(n)])
        return st

    # --------------------------------------------------------------- stepping
    def step(self):
        c, s, rng, n = self.cfg, self.state, self.rng, self.cfg.n_robots
        cmd = self.policy(self, s) if self.policy else {}
        allowed = cmd.get("thrust_allowed", np.ones(n, bool))
        force_tumble = cmd.get("force_tumble", np.zeros(n, bool))
        force_thrust = cmd.get("force_thrust", np.zeros(n, bool))  # run resistance 0: fire during a run
        evade_cmd = cmd.get("command_evade")  # (N, 3) headings, NaN rows = no command
        if evade_cmd is not None:
            for i in np.flatnonzero(np.isfinite(evade_cmd).all(axis=1)):
                if s.mode[i] != EVADE and self.thrust[i] > 0:
                    d = np.array(evade_cmd[i], float)
                    if c.regime == "arena":
                        d[2] = 0
                    s.evade_dir[i] = d / (np.linalg.norm(d) + 1e-12)
                    s.mode[i], s.mode_left[i] = EVADE, c.evade_reorient_s

        # mode transitions
        s.mode_left -= c.dt
        for i in range(n):
            if force_tumble[i] and s.mode[i] != TUMBLE:
                s.mode[i], s.mode_left[i] = TUMBLE, c.tumble_s
            elif s.mode[i] == EVADE and s.mode_left[i] <= 0:
                # slew complete: heading is the commanded one, within the cone; then burn
                d = s.evade_dir[i]
                perp = np.cross(d, random_unit(rng, 1)[0])
                while np.linalg.norm(perp) < 1e-6:
                    perp = np.cross(d, random_unit(rng, 1)[0])
                perp /= np.linalg.norm(perp)
                ang = np.radians(c.evade_cone_deg) * rng.random()
                h = np.cos(ang) * d + np.sin(ang) * perp
                if c.regime == "arena":
                    h[2] = 0
                    h /= np.linalg.norm(h)
                s.heading[i] = h
                s.mode[i], s.mode_left[i] = RUN, c.evade_burn_s
                s.firing[i] = self.thrust[i] > 0
                s.evade_dir[i] = np.nan
            elif s.mode[i] == RUN and s.mode_left[i] <= 0:
                s.mode[i], s.mode_left[i] = TUMBLE, c.tumble_s
            elif s.mode[i] in (TUMBLE, COAST) and s.mode_left[i] <= 0:
                h = random_unit(rng, 1)[0]
                if c.heading_mode == "adversarial" and n > 1:  # aim at the nearest robot
                    d = np.linalg.norm(s.p - s.p[i], axis=1)
                    d[i] = np.inf
                    tgt = s.p[int(np.argmin(d))] - s.p[i]
                    h = tgt / (np.linalg.norm(tgt) + 1e-12)
                if c.regime == "arena":
                    h[2] = 0
                    h /= np.linalg.norm(h)
                s.heading[i] = h
                s.mode[i], s.mode_left[i] = RUN, c.run_s
                s.firing[i] = (rng.random() > c.run_resistance) and self.thrust[i] > 0  # paper: run iff u > r

        thrusting = (s.mode == RUN) & (s.firing | force_thrust) & allowed
        self.last_thrusting = thrusting
        self.last_thrust_t[thrusting] = s.t
        a = np.where(thrusting[:, None], s.heading * (self.thrust / c.mass_kg)[:, None], 0.0)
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
                nrm = d / (dist + 1e-12)
                v_rel = s.v[j] - s.v[i]
                closing = float(max(-np.dot(v_rel, nrm), 0.0))  # approach speed along the line between them
                if dist < c.d_min_m and (i, j) not in self.inside:
                    self.inside.add((i, j))
                    since_thrust = s.t - max(self.last_thrust_t[i], self.last_thrust_t[j])
                    # entered the d_min failure set: (t, kind, pair, time since thrust, closing speed, |v_rel|)
                    self.events.append((s.t, "near", (i, j), since_thrust, closing, float(np.linalg.norm(v_rel))))
                elif dist >= c.d_min_m:
                    self.inside.discard((i, j))
                if dist >= 2 * c.radius_m * 1.05:
                    self.touching.discard((i, j))
                if dist < 2 * c.radius_m:  # physical contact: inelastic bounce
                    if (i, j) not in self.touching:
                        self.touching.add((i, j))
                        # physical contact: (t, kind, pair, closing speed at impact, |v_rel|)
                        self.events.append((s.t, "contact", (i, j), closing, float(np.linalg.norm(v_rel))))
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
        prev_unseen = s.since_seen.copy()
        new_frame = int((s.t + c.dt) * c.camera_fps) != int(s.t * c.camera_fps)
        for i in range(c.n_robots):
            if s.vis_left[i] <= 0:
                s.seen[i] = not s.seen[i]
                s.vis_left[i] = self.sensor.draw(i, s.seen[i])
                if s.seen[i]:
                    s.tier[i] = self.sensor.draw_tier(i)
            if not new_frame:
                s.since_seen[i] += c.dt
                continue
            onboard_fix = None
            if not s.seen[i] and c.onboard:
                onboard_fix = self._onboard(i)
            if onboard_fix is not None:
                meas = onboard_fix
                s.tier[i] = "onboard"
            elif s.seen[i]:
                meas = s.p[i] + self.sensor.noise(s.tier[i])
            if s.seen[i] or onboard_fix is not None:
                if s.since_seen[i] < 0.5:  # smoothed velocity from consecutive fixes
                    v_new = (meas - s.p_hat[i]) / max(s.since_seen[i] + c.dt, c.dt)
                    s.v_hat[i] = 0.9 * s.v_hat[i] + 0.1 * v_new
                s.p_hat[i] = meas
                s.since_seen[i] = 0.0
            else:
                s.since_seen[i] += c.dt
        if c.unseen_fail_s > 0:  # loss of awareness is part of the failure set
            for i in range(c.n_robots):
                if prev_unseen[i] <= c.unseen_fail_s < s.since_seen[i]:
                    self.events.append((s.t, "aware", i, float(s.since_seen[i])))

    def _onboard(self, i):
        """Robot i seen by a neighbour's onboard camera (camera along its heading)?"""
        c, s, rng = self.cfg, self.state, self.rng
        cos_half = np.cos(np.radians(c.onboard_fov_deg / 2))
        for k in range(c.n_robots):
            if k == i or not s.seen[k]:
                continue
            d = s.p[i] - s.p[k]
            r = np.linalg.norm(d)
            if r <= c.onboard_range_m and d @ s.heading[k] / (r + 1e-12) >= cos_half:
                rel = d + rng.normal(0, c.onboard_rel_sigma * r, 3)
                return s.p_hat[k] + rel  # neighbour's own estimate plus the relative fix
        return None

    # ---------------------------------------------------------------- running
    def run(self, seconds, log_every=1):
        n_steps = int(round(seconds / self.cfg.dt))
        log = {k: [] for k in ("t", "p", "v", "mode", "p_hat", "since_seen", "seen", "min_dist", "thrusting")}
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
                log["thrusting"].append(self.last_thrusting.copy())
                dmin = min((np.linalg.norm(s.p[i] - s.p[j]) for i in range(len(s.p))
                            for j in range(i + 1, len(s.p))), default=np.inf)
                log["min_dist"].append(dmin)
        return {k: np.array(v) for k, v in log.items()}

    def summary(self):
        kinds = [e[1] for e in self.events]
        return {"t_end": self.state.t, "d_min_entries": kinds.count("near"),
                "aware_entries": kinds.count("aware"),
                "contacts": kinds.count("contact"), "wall_hits": kinds.count("wall")}
