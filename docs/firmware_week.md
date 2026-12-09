# Firmware week: measuring what the evade filter assumes

The safety filter's evade maneuver (`safety/evade_filter.py`) rests on three
numbers that were assumed, never measured: the time to slew to a commanded
heading (`reorient_s`, 1.0 s), the heading error after the slew
(`cone_deg`, 30°), and the thrust the burn delivers (fleet sheet 8.8–10.8 mN
at full power; the flight drift fit implies ~4× less — `docs/docs.md` §6
item 15). Plus two properties of the link the demo depends on: command
latency and the deadman. This is the bench plan to measure all five, with
the firmware on the `safety-filtering` branch of `tumblenauts-firmware`
(commanded maneuvers: `EVADE` / `TURN` / `BURN`, see
`experiments/ZeroG-Nov/CHECKOUT_COMMANDS.md` there) and the laptop side in
`realtime/safety_link.py`.

Everything below writes to the robot's SD card (`MNV_START` / `MNV_END`
events, 100 Hz run rows with motor PWMs when a RUN is open) and is echoed
by the base on USB, so the laptop log is the second copy.

## 0. Setup (once)

```bash
cd ../tumblenauts-firmware && git checkout safety-filtering
~/.pio-venv/bin/pio run -e base -t upload                 # base on USB
~/.pio-venv/bin/pio run -e agent -t upload                # each robot, in turn
```

Then on the base's serial console (115200): `LIST`, `PING <id>`,
`REQ <id> SELFTEST`, `REQ <id> TARE` with the robot still (gyro bias; the
maneuver integrates the gyro, so a stale bias drifts the angle — re-TARE
after any battery change). `REQ <id> EVCFG` prints the maneuver settings.

Mount for the turn tests: the robot must be free to rotate about one axis
with as little friction as possible — hanging from a thin line through its
centre (yaw about the line), or on a low-friction turntable. Note which body
axis is free; the flywheel whose body axis matches is the one to test first.

## 1. Which body axis does each flywheel turn? (5 min per robot)

```
REQ <id> TURN 1 90
REQ <id> TURN 2 90
```

Read the `EVADE DONE` line: `ax/ay/az` are the integrated gyro angles per IMU
axis. The axis that carries the 90° is the body axis of that flywheel; the
sign says which way positive PWM turns the body. Record per robot in
`rigs/zerog_fleet.json` (new fields `wheel1_axis`, `wheel2_axis`, e.g.
`"+z"`). If the free axis of the mount does not match the flywheel, the body
will not turn (friction) — switch the mount, not the wheel.

## 2. Slew time and heading error → `reorient_s`, `cone_deg` (30 min per robot)

Start from `EVCFG lead=0 stop=2` (reverse the wheel to stop the body; the
default). For PWM in {150, 200, 255} and angle in {30, 60, 90, 180}, five
repetitions each:

```
REQ <id> TURN <w> <angle> <pwm>
```

From each `EVADE DONE`: `slew_ms` (wheel on), `stop_ms` (wheel reversed
until the body rate fell under `rate`), `deg` (total rotation), `rate` (body
rate at the end). Derived:

- slew time = `slew_ms + stop_ms` per angle and PWM → `reorient_s` is the
  value at the angle the filter needs (90° is the typical "away from the
  nearest robot" change; use the 90° row).
- heading error = `deg − angle` per repetition → its 95th percentile is
  `cone_deg`. If the error is a consistent overshoot, set `EVCFG lead=<overshoot>`
  and repeat the 90° row: the cone should shrink to the repeatability.
- if `stop=2` oscillates (rate never falls under 10 °/s within `stopmax`),
  raise `EVCFG rate=20` or lower the PWM; if the body stops by itself on the
  mount (friction), try `stop=0` and compare — but the flight case is free
  space, where `stop=2` is the only way to stop the body.

Put the table in `motion/evade_calibration.json` (per robot: wheel, PWM,
angle, slew_ms, stop_ms, deg, n) and update `sim/tumblesim.py`
`evade_reorient_s` / `evade_cone_deg` and the filter defaults from it.

## 3. Thrust → the burn model and the thrust discrepancy (20 min per robot)

Robot on a scale (or a load cell) with the thruster pointing up, so a burn
pushes down:

```
REQ <id> BURN 2000 100
REQ <id> BURN 2000 150
REQ <id> BURN 2000 200
REQ <id> BURN 2000 255
```

Read the scale during the plateau (the last second). Thrust (mN) =
Δmass (g) × 9.81. This gives thrust vs PWM for the fleet and answers item 15:
the flown presets used PWM 100–250, so the burn acceleration the filter
should assume is thrust(PWM)/0.16 kg at the PWM that will fly, not the
full-power sheet value. Record in `rigs/zerog_fleet.json`
(`thrust_mN_by_pwm`).

## 4. Command latency (10 min, once)

Laptop → base → robot → reply, timed on the laptop:

```bash
python realtime/live_loop.py --dry-run --video <any clip> --seconds 5   # sanity: the loop runs
python - <<'EOF'
import serial, time, sys
sys.path.insert(0, "realtime"); from safety_link import encode_turn, parse_maneuver_line
p = serial.Serial("/dev/cu.usbmodem*".replace("*", "XXXX"), 115200, timeout=1)   # fill in the port
rt = []
for k in range(50):
    t0 = time.perf_counter(); p.write(encode_turn(6, 1, 0.0).encode())
    while True:
        line = p.readline().decode(errors="replace")
        if not line: break
        if parse_maneuver_line(line): rt.append((time.perf_counter() - t0) * 1000); break
    time.sleep(0.2)
import numpy as np; print("round trip ms: median %.1f p95 %.1f n %d" % (np.median(rt), np.percentile(rt, 95), len(rt)))
EOF
```

(`TURN 1 0` is rejected as "nothing to do" without moving anything — it still
measures the full path.) Half the round trip is the command latency the
filter sees; it belongs in `safety/common.py` next to `dt_ctrl` and in the
guarantees table (`docs/writeups/guarantees.md`), as a fixed delay on top of
the 0.1 s control period.

## 5. Deadman and veto during a maneuver (10 min)

With `REQ <id> SAFE ON` and `realtime/live_loop.py --serial <port> --camera 0`
running (or by hand: `SAFETY 20` lines from the console every 100 ms):

1. `REQ <id> TURN 1 720 150` — a long slew; while it turns, kill the
   SAFETY stream (Ctrl-C the loop, or stop typing). The wheel must stop
   within 600 ms and the base must print `EVADE DONE ... reason=gate`.
   `REQ <id> SAFE?` shows `vetoes=` incremented.
2. Same, but send `SAFETY 0` (an explicit veto) instead: same result,
   immediately.
3. `REQ <id> BURN 3000 150` and veto mid-burn: thruster off at once.
4. With the stream healthy, `REQ <id> EVADE 1 90 1000`: the full maneuver
   runs and the step list (if a BENCH run is active) resumes afterwards
   (`MNV_END` followed by the step's motors in the run rows).

These four are the protocol semantics the loopback test already checks in
software (`python realtime/test_safety_link.py`, `test_maneuver_state_machine`);
the bench run confirms them on the radio.

## 6. What feeds back into the safety branch

| measured | goes to |
|---|---|
| wheel → body axis, sign | `rigs/zerog_fleet.json`; the laptop's world-heading → (wheel, angle) mapping in `realtime/live_loop.py` (not written until this is known) |
| slew time at 90° | `sim/tumblesim.py evade_reorient_s`, `EvadeFilter(reorient_s=)`, guarantees table |
| heading error p95 | `evade_cone_deg`, `EvadeFilter(cone_deg=)` |
| thrust vs PWM | `rigs/zerog_fleet.json`, `EvadeFilter(thrust_n=)`, `docs/docs.md` item 15 |
| command latency | `safety/common.py` fixed delay; guarantees table |
| deadman on the radio | one sentence in the paper's actuation section |

After step 2 the live loop can be given the evade path: `--filter evade`,
with the robot's heading from the tag attitude (the fast tracker PnPs the
tags, so the rotation is available) turned into "wheel, signed angle" by
projecting the filter's commanded direction onto the plane of the calibrated
flywheel axis. That is a one-evening change once the axis mapping exists;
until then the loop streams the coast gate only.

## Session 1 — 2026-12-08, Lipo-2 (id 102) on USB, no base

Bench: robot tethered by USB, suspended from the cable; PWM capped at 200
by the user to spare the motors. Firmware: branch agent + a USB console
(same verbs as the radio, replies prefixed `> `). Robot boots ARMED with
the compiled default sweep and re-arms on every reboot (opening the USB
port pulses reset), so every session starts with `DISARM`.

| test | result |
|---|---|
| boot, IMU, console | id 102 Lipo-2, IMU OK, SD absent (fine on USB); command → reply 2–8 ms over USB |
| maneuver state machine | SLEW → STOP → BURN with timeouts, `EVADE DONE` result lines, `EVADE?` live phase: all as designed |
| flywheels 1 and 2, both directions, PWM 120–200, 3–6 s, 13 runs | **stalled: audible hum, no rotation** (user's eyes). IMU identical to the no-motor baseline (accel sd 0.021 m/s², gyro < 3 °/s, same 0.7 °/s drift in every run = cable swing + bias). No axis mapping, slew time or cone from this unit |
| thruster, PWM 100, 0.5 s | spins, visibly moves the suspended robot: battery and driver supply are fine, so the stall is the wheel side (seized wheel or wheel-side wiring on this older LiPo unit) |
| veto mid-burn (`BURN 3000 100`, then `SAFE ON` at 1.0 s) | thruster off 6 ms after the gate closed; `EVADE DONE reason=gate burn_ms=1019`, `SAFE_COAST`, `vetoes=1` |
| gated robot | `BURN` → `ERR gated`; `SAFE OFF` → `SAFE_RESUME`, next `BURN` runs normally |

Notes: id 102 is outside the 32-bit SGATE mask, so on this robot `SAFE ON`
is a permanent veto — which is the deadman case, and is what was tested;
the allow path needs a Z-fleet id. The flywheel stall means steps 1–2 of
this plan (axis mapping, slew/cone) need a Z robot or a repaired wheel;
step 3 (thrust vs PWM on a scale) and step 5 are doable on Lipo-2.

Later in session 1 (after the LiPo ids were given SGATE bits 16–31):

| test | result |
|---|---|
| allow by mask (`SAFE ON`, `SGATE 1 20000`) | gate opens (`SAFE_RESUME`), `BURN` runs |
| veto by mask (`SGATE 2 0`) | `BURN` → `ERR gated` |
| deadman during a burn (one allow, then silence) | thruster cut at **600 ms** exactly (`burn_ms=600 reason=gate`, `age_ms=620`) |
| flywheel drive vs the old sketch (`basic/motors/serial_motor_control.cpp`) | identical pins, 1 kHz / 8-bit, same IN1-PWM / IN2-low pattern; only idle differs (brake vs coast). The wheels not starting at PWM ≤ 200 is not a firmware difference |
| propeller spin-up signature | 14–18 °/s reaction kick about IMU **z** at every burn start → thrust axis = body z; accelerometer at noise (~0.03 m/s² at PWM 200) |

Live loop gained `--direct` (robot on USB, the loop plays the base) and sends
`BURN` for the filter's forced recovery burns (`realtime/live_loop.py`).

**Flywheel verdict (end of session 1):** the original bench sketch
(`basic/motors/serial_motor_control.cpp`, now buildable as `pio run -e
motortest`) was flashed back and driven at 255 in both directions: the same
hum, no rotation, confirmed by eye. The agent firmware is cleared; Lipo-2's
two flywheels are mechanically stuck or their H-bridge channels are dead.
Flywheel calibration (plan steps 1–2) needs another robot. Lipo-2 remains
the propeller/gate bench unit.

## Propeller-based safety: what is implemented (2026-12-08, user's decision for Talk B)

Filters A, B, F and P actuate only the propeller (coast gate + burns along
the current heading), so they are the hardware path; Filter E's flywheel
slew is "ongoing work" until a robot with working wheels exists.

End-to-end path, verified in a dry run on the two-robot 2026-10-15 lab clip:

```bash
python realtime/live_loop.py --dry-run --direct \
    --video "/Users/sonalbhatia/Desktop/tumblenauts/10:15 calib runs/by_camera/2026-10-15_blue_rod.MP4" \
    --start-s 348 --seconds 8 --robots robots.json \
    --id "Robot A (tags 0-2)=101" --id "Robot B (tags 3-5)=102" --id "Robot 7=107"
```

→ 44 control periods, `SGATE <seq> <mask>` lines with the LiPo bits (0x420000
= Robot B id 102 bit 17 + Robot 7 id 107 bit 22), coast fraction 0.32 as the
robots approach, forced burns go out as `BURN <ms> <pwm>` (none were forced
in this clip). `--id NAME=ID` maps the lab tag-map names to wire ids.

Live, with the robot on USB (no base):

```bash
python realtime/live_loop.py --direct --serial /dev/cu.usbmodem1201 --camera 0 \
    --robots robots.json --id "<this robot's tag-map name>=102" --burn-pwm 150
```

The loop disarms the robot, sets `SAFE ON`, streams one `SGATE` per 100 ms
(600 ms deadman on the robot), and ends with an all-coast gate. Needs: macOS
camera permission for the terminal/IDE running it (the process could not
open the camera from this session: "not authorized to capture video"), and a
second tagged robot (or a printed tag set from robots.json) in view, since
the pairwise filter only starts with two robots tracked.
