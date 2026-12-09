"""Live actuation loop: camera -> fast tracker -> safety filter -> SAFETY stream.

The full closed loop for the benchtop/arena demo, one process:

  1. FastTagTracker finds every robot's tags in each camera frame and PnPs
     them to metric centres (camera frame, same as command_bridge).
  2. Every control period (10 Hz) the coast-barrier filter decides, per robot,
     whether a thrust burn now could violate the pairwise safety barrier.
  3. The verdicts go to the base node as one "SAFETY <maskhex>" line per
     period (realtime/safety_link.py); the base broadcasts them to the fleet,
     and any robot with SAFE ON coasts whenever its bit is 0 — or whenever the
     stream dies (600 ms deadman on the robot, so Ctrl-C here means coast).

Benchtop checklist (firmware: safety-filtering branch):
  base plugged into this laptop               pio run -e base -t upload
  robots flashed + SAFE armed                 REQ <id> SAFE ON   (or ALL SAFE ON)
  robot sanity check                          REQ <id> SAFE?
  then:  python realtime/live_loop.py --camera 0 --serial /dev/cu.usbmodem*

Without hardware, --dry-run prints the SAFETY lines instead. With --video the
camera is replaced by recorded footage played at its own fps (offline demo).

Forced recovery burns (the filter's force_thrust, Filter P/E recovery) go out
as "REQ <id> BURN <ms> <pwm>" (propeller only; the bench showed the LiPo
units' flywheels do not reorient the body, so no EVADE is sent from here).

--direct: the robot itself is on this USB port (no base; agent.cpp USB
console). The loop then plays the base: "SAFE ON" once, one "SGATE <seq>
<maskhex>" per control period (the robot's 600 ms deadman still applies),
"BURN ..." without the REQ prefix, and an all-coast SGATE at the end.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "realtime"))
from common import Bounds  # noqa: E402
from command_bridge import BridgeFilter, LiveState  # noqa: E402
from fast_tracker import FastTagTracker  # noqa: E402
from safety_link import encode_burn, encode_safety, mask_of, register_wire_ids, wire_id  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--camera", type=int, help="live camera index (OpenCV)")
    src.add_argument("--video", help="recorded footage instead of a camera")
    ap.add_argument("--start-s", type=float, default=0.0, help="--video only")
    ap.add_argument("--robots", default="robots_zerog.json")
    ap.add_argument("--rig", default="rigs/2026-10-15_arena.json")
    ap.add_argument("--serial", help="base node port; omit with --dry-run")
    ap.add_argument("--dry-run", action="store_true", help="print SAFETY lines instead of sending")
    ap.add_argument("--direct", action="store_true", help="--serial is the robot's own USB port, not the base")
    ap.add_argument("--burn-pwm", type=int, default=150, help="thruster PWM for forced recovery burns (<= 200 on the bench)")
    ap.add_argument("--id", action="append", default=[], metavar="NAME=ID",
                    help="wire id for a tracker name that carries none, e.g. \"Robot B (tags 3-5)=102\"")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until EOF/Ctrl-C)")
    ap.add_argument("--out", default="realtime/out/live")
    args = ap.parse_args()
    if not args.serial and not args.dry_run:
        ap.error("--serial <port> or --dry-run")

    register_wire_ids(dict(kv.rsplit("=", 1) for kv in args.id))
    tracker = FastTagTracker(ROOT / args.robots, ROOT / "tracks/error_model.json", ROOT / args.rig)
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))

    port = None
    seq = 0
    burn_ms = int(b.dt_ctrl * 1000) + 50      # one control period, overlapping the next decision

    def gate_line(mask):
        nonlocal seq
        if args.direct:
            seq += 1
            return f"SGATE {seq} {mask:X}\n"
        return encode_safety(mask)

    def burn_line(name):
        rid = wire_id(name)
        if rid is None:
            return None
        line = encode_burn(rid, burn_ms, args.burn_pwm)
        return line.split(" ", 2)[2] if args.direct else line     # drop "REQ <id> " on USB

    if args.serial:
        import serial
        port = serial.Serial(args.serial, 115200, timeout=0)
        if args.direct:
            time.sleep(0.5)                   # the port open resets the robot; it boots ARMED
            port.write(b"DISARM\nSAFE ON\n")

    if args.camera is not None:
        cap = cv2.VideoCapture(args.camera)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    else:
        cap = cv2.VideoCapture(args.video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 50.0
        if args.start_s:
            cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * args.start_s)

    out = Path(ROOT / args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "commands.jsonl", "w")

    # The filter is sized to the robots it has seen: it starts once >= 2 robots
    # have fixes, and a robot joining later restarts it with the larger roster
    # (cheap: the velocity estimator warms back up in ~1 s of fixes).
    filt = None
    roster = []
    fixes = {}            # robot -> (t, p) latest
    last_fix_t = {}
    shift = 500.0         # camera frame -> the huge fictional box, as in command_bridge
    next_ctl = 0.0
    lat, masks, denied, steps = [], 0, 0, 0
    t0 = time.perf_counter()
    print(f"live loop: {'camera %d' % args.camera if args.camera is not None else args.video}"
          f" -> coast filter -> {'serial ' + args.serial if port else 'dry run'}", flush=True)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            now = time.perf_counter() - t0
            if args.seconds and now > args.seconds:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            t_tr = time.perf_counter()
            _, centres, _ = tracker.process(gray)
            ms_track = (time.perf_counter() - t_tr) * 1000
            for r, p in centres.items():
                fixes[r] = (now, p)

            if now < next_ctl:
                continue
            next_ctl = now + b.dt_ctrl

            known = sorted(fixes)
            if len(known) >= 2 and known != roster:
                roster = known
                filt = BridgeFilter(b, len(roster), arena=(1000.0, 1000.0, 1000.0))
            if filt is None:
                if port:
                    port.write(gate_line(0).encode())      # nothing tracked -> all coast
                continue

            n = len(roster)
            p_hat = np.zeros((n, 3))
            since = np.zeros(n)
            for k, r in enumerate(roster):
                ft, fp = fixes[r]
                p_hat[k] = fp + shift
                new = ft > last_fix_t.get(r, -1)
                since[k] = 0.0 if new else min(now - ft, b.T_max)
                if new:
                    last_fix_t[r] = ft
            s = LiveState(t=now, p_hat=p_hat, since_seen=since, tier=["trusted"] * n,
                          heading=np.zeros((n, 3)), mode=np.zeros(n, int), firing=np.ones(n, bool))
            tic = time.perf_counter()
            cmd = filt(None, s)
            lat.append((time.perf_counter() - tic) * 1000 + ms_track)
            steps += 1
            allowed = [r for k, r in enumerate(roster) if cmd["thrust_allowed"][k]]
            forced = [r for k, r in enumerate(roster) if cmd.get("force_thrust", np.zeros(n, bool))[k]]
            denied += n - len(allowed)
            mask = mask_of(allowed)
            masks += 1
            line = gate_line(mask)
            burns = [bl for bl in (burn_line(r) for r in forced) if bl]
            if port:
                port.write(line.encode())
                for bl in burns:
                    port.write(bl.encode())
                while port.in_waiting:  # echo the base's/robot's replies (SAFETY OK, BURN OK, EVADE DONE ...)
                    sys.stdout.write("base: " + port.readline().decode(errors="replace"))
            if args.dry_run:
                print(f"t={now:7.2f}  {line.strip():14s} allowed={','.join(allowed) or '-'}"
                      + (f"  burn={','.join(forced)}" if forced else ""), flush=True)
            log.write(json.dumps({"t": round(now, 2), "mask": f"{mask:X}",
                                  "allowed": allowed, "forced": forced, "tracked": roster,
                                  "ms": round(lat[-1], 1)}) + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        if port:
            # one all-coast gate; the deadman owns the rest (SAFE stays ON on the robot)
            port.write(gate_line(0).encode() if args.direct else b"SAFETY OFF\n")
            port.close()
        log.close()

    if lat:
        a = np.array(lat)
        summary = {"control_periods": steps, "safety_lines": masks,
                   "coast_fraction": round(denied / max(steps * max(len(roster), 1), 1), 3),
                   "latency_ms_track_plus_filter": {"mean": round(float(a.mean()), 1),
                                                    "p95": round(float(np.percentile(a, 95)), 1),
                                                    "max": round(float(a.max()), 1)},
                   "deadline_misses_over_100ms": int((a > 100).sum())}
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
