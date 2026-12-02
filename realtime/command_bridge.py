"""Camera-to-command bridge: detections -> safety filter -> per-robot commands.

This is the integration point for firmware access: it runs the same safety
filter used in simulation against real tag detections, and emits one command
per robot per control period (10 Hz), with the robot's MAC address attached so
the base-node dashboard can relay it over ESP-NOW.

Until the firmware lands it runs in replay mode against recorded detections,
which demonstrates the full loop (PnP -> estimates -> filter -> commands) and
measures whether the filter meets the 0.1 s control period on this laptop.

Conservative live model (no telemetry yet): every robot is assumed to be in a
run phase and willing to fire at any time, with an unknown heading, so a burn
grows the reachable ball in every direction. Once IMU telemetry arrives over
ESP-NOW, the heading plugs into the same filter and burns become directional.

Usage:
    python realtime/command_bridge.py --detections output/fullrate/2026-10-15_blue_rod \
        --rig rigs/2026-10-15_arena.json --fps 119.88 --out realtime/out/bridge
    # firmware (safety-filtering branch): add --serial <port> to stream one
    # "SAFETY <maskhex>" line per control period to the base node, which relays
    # it to the fleet as SGATE broadcasts (see realtime/safety_link.py)
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "reconstruction"))
from common import Bounds  # noqa: E402
from coast_filter import CoastFilter  # noqa: E402
from calibrate_from_tags import tag_object_points  # noqa: E402
from relative_tracks import load, robot_positions  # noqa: E402
from safety_link import encode_safety, mask_of  # noqa: E402


class BridgeFilter(CoastFilter):
    """Coast barrier with direction-unknown burns (no heading telemetry yet)."""

    def prepare(self, s, est):
        n = self.n
        self.balls0 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 0) for i in range(n)]
        self.balls1 = [self.robot_ball(est["p"][i], est["v"][i], est["rho"][i], est["nu"][i], 1, None)
                       for i in range(n)]


@dataclass
class LiveState:
    t: float
    p_hat: np.ndarray
    since_seen: np.ndarray
    tier: list
    heading: np.ndarray
    mode: np.ndarray
    firing: np.ndarray


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True, help="folder with detections.csv")
    ap.add_argument("--rig", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--fleet", default="rigs/zerog_fleet.json", help="MAC registry (flight robots)")
    ap.add_argument("--focal", type=float, default=1270.0)
    ap.add_argument("--min-side", type=float, default=20)
    ap.add_argument("--out", default="realtime/out/bridge")
    ap.add_argument("--serial", help="serial port of the base node (firmware mode)")
    args = ap.parse_args()

    rig = json.loads(Path(args.rig).read_text())["robots"]
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}
    macs = {}
    if Path(args.fleet).exists():
        for r in json.loads(Path(args.fleet).read_text())["robots"]:
            macs[r["name"]] = r["mac"]

    dets = load([Path(args.detections)], args.robots, args.min_side, every=1)
    cam = next(iter(dets))
    pos = robot_positions(dets[cam], args.focal, (0.0, 0.0), objp, offsets)
    robots = sorted({r for _, r in pos})
    fixes = {r: sorted((fr / args.fps, p) for (fr, rr), p in pos.items() if rr == r) for r in robots}
    n = len(robots)
    print(f"{cam}: {len(pos)} fixes, robots: {', '.join(robots)}")

    # Positions are in the CAMERA frame (no shared arena frame yet), so the net
    # cannot be modelled: the robots are placed far inside a huge fictional box.
    # On the flight the two stereo pairs give a shared frame and the real box.
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    filt = BridgeFilter(b, n, arena=(1000.0, 1000.0, 1000.0))
    shift = 500.0
    port = None
    if args.serial:
        import serial  # firmware mode only
        port = serial.Serial(args.serial, 115200)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "commands.jsonl", "w")
    t0 = min(f[0][0] for f in fixes.values())
    t1 = max(f[-1][0] for f in fixes.values())
    idx = {r: 0 for r in robots}
    last_fix_t = {r: -np.inf for r in robots}
    lat = []
    denied = steps = 0
    for t in np.arange(t0, t1, b.dt_ctrl):
        p_hat = np.zeros((n, 3))
        since = np.zeros(n)
        for k, r in enumerate(robots):
            fx = fixes[r]
            while idx[r] + 1 < len(fx) and fx[idx[r] + 1][0] <= t:
                idx[r] += 1
            ft, fp = fx[idx[r]]
            p_hat[k] = fp + shift
            since[k] = 0.0 if ft > last_fix_t[r] else min(t - ft, b.T_max)  # new fix this period?
            if ft > last_fix_t[r]:
                last_fix_t[r] = ft
        s = LiveState(t=float(t), p_hat=p_hat, since_seen=since, tier=["trusted"] * n,
                      heading=np.zeros((n, 3)), mode=np.zeros(n, int), firing=np.ones(n, bool))
        tic = time.perf_counter()
        cmd = filt(None, s)
        lat.append(time.perf_counter() - tic)
        steps += 1
        allowed_names = []
        for k, r in enumerate(robots):
            allowed = bool(cmd["thrust_allowed"][k])
            denied += not allowed
            if allowed:
                allowed_names.append(r)
            line = {"t": round(float(t), 2), "robot": r, "mac": macs.get(r),
                    "cmd": "allow" if allowed else "coast"}
            log.write(json.dumps(line) + "\n")
        if port:  # one SAFETY line per control period, the base fans it out
            port.write(encode_safety(mask_of(allowed_names)).encode())
    if port:  # end of stream: one all-coast gate, then the fleet's deadman owns it
        port.write(b"SAFETY OFF\n")
    lat_ms = 1e3 * np.array(lat)
    summary = {"camera": cam, "robots": robots, "steps": steps, "window_s": round(t1 - t0, 1),
               "coast_commands": denied, "coast_fraction": round(denied / max(steps * n, 1), 3),
               "latency_ms": {"mean": round(float(lat_ms.mean()), 2), "p95": round(float(np.percentile(lat_ms, 95)), 2),
                              "max": round(float(lat_ms.max()), 2)},
               "deadline_misses_over_100ms": int((lat_ms > 100).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
