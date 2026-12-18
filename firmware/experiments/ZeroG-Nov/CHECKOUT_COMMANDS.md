# ZeroG-Nov checkout — protocol

Bench bring-up check for the Tumblenaut fleet. **Nothing is plugged into the
robots.** The laptop talks USB serial to the **base node** (an ESP32); the
base relays every check to a robot over ESP-NOW and prints the reply back.

```
dashboard ──USB 115200── base node ──ESP-NOW── robot
   (main.py)              (zerognov-base.cpp)   (zerognov-agent.cpp)
```

Firmware source is in this folder: `zerognov-base.cpp`, `zerognov-agent.cpp`,
`now_link.h` (the ESP-NOW layer). To build, copy them into the repo `src/`,
renaming the two `.cpp` to match the existing PlatformIO envs:

| from `experiments/ZeroG-Nov/` | to `src/` |
|---|---|
| `zerognov-base.cpp`  | `base.cpp`   (`[env:base]` builds this) |
| `zerognov-agent.cpp` | `agent.cpp`  (`[env:agent]` builds this) |
| `now_link.h`         | `now_link.h` |

`src/mac.h` is already there. Then `pio run -e base -t upload` (ESP32) and
`pio run -e agent -t upload` (XIAO ESP32-S3, once per robot). No
`platformio.ini` change needed.

## Fleet (`mac.h`)

`mac.h` lives here and is mirrored to `src/mac.h` — edit either and copy across,
like `now_link.h`.

### ZeroG-Nov fleet — ids 1–10

| id | name | colour | MAC |
|----|------|--------|-----|
| Z1  | Midnight | Purple/Black        | `xx:xx:xx:xx:xx:xx` |
| Z2  | Alpine   | Blue/Pink           | `xx:xx:xx:xx:xx:xx` |
| Z3  | Pembroke | Pink/Blue           | `xx:xx:xx:xx:xx:xx` |
| Z4  | Wakanda  | Purple/Black        | `xx:xx:xx:xx:xx:xx` |
| Z5  | Dora     | Purple/Orange       | `xx:xx:xx:xx:xx:xx` |
| Z6  | Barbie   | Pink/Yellow         | `xx:xx:xx:xx:xx:xx` |
| Z7  | Sunset   | Pink/Purple/Yellow  | `xx:xx:xx:xx:xx:xx` |
| Z8  | Baja     | Purple/Blue/Green   | `xx:xx:xx:xx:xx:xx` |
| Z9  | Frozen   | Purple/Yellow/Blue  | `xx:xx:xx:xx:xx:xx` |
| Z10 | Mermaid  | Purple/Teal         | `xx:xx:xx:xx:xx:xx` |

### LiPo fleet (older robots) — ids 101+

The number printed on each robot is kept, but **offset by `LIPO_ID_BASE` (100)**
so it cannot collide with a ZeroG id: LiPo 1, 2 and 7–10 would otherwise land on
top of Z1, Z2 and Z7–Z10 and the base would unicast to whichever matched first.
The robot labelled `7` is id `107` and appears as `Lipo-7`.

| id | name | MAC |
|----|------|-----|
| 101 | Lipo-1  | `xx:xx:xx:xx:xx:xx` |
| 102 | Lipo-2  | `xx:xx:xx:xx:xx:xx` |
| 107 | Lipo-7  | `xx:xx:xx:xx:xx:xx` |
| 108 | Lipo-8  | `xx:xx:xx:xx:xx:xx` |
| 109 | Lipo-9  | `xx:xx:xx:xx:xx:xx` |
| 110 | Lipo-10 | `xx:xx:xx:xx:xx:xx` |
| 111 | Lipo-11 | `xx:xx:xx:xx:xx:xx` |
| 112 | Lipo-12 | `xx:xx:xx:xx:xx:xx` |
| 113 | Lipo-13 | `xx:xx:xx:xx:xx:xx` |
| 114 | Lipo-14 | `xx:xx:xx:xx:xx:xx` |

Both fleets run the **same agent firmware** — a robot finds its own id by
looking its STA MAC up in `robotList[]` at boot, so an old robot just needs
reflashing to join. Everything downstream (`SCAN`, `REQ <id>`, `ALL`, the
dashboard) is id-driven and needs no changes.

Base MAC `xx:xx:xx:xx:xx:xx`. Add robots by extending `robotList[]`;
`nameFromId()` / `colorFromId()` are there for firmware that wants the labels.

## Two layers

### 1. Base serial grammar — what the dashboard sends over USB

One command per line, `\n` terminated. The base prefixes every robot reply with
the robot id so the dashboard can route it.

| Send | Reply | Notes |
|------|-------|-------|
| `LIST` | `ROBOTS 1:Midnight 2:Alpine 3:Pembroke 4:Wakanda 5:Dora` | `id:name` tokens from `src/mac.h` |
| `SCAN` | `<id> PONG` per responder, then `SCAN DONE` | broadcast discovery, ~1.2 s window |
| `PING <id>` | `<id> PONG` / `<id> TIMEOUT` | link + app round-trip to one robot |
| `PINGQ <id>` | `<id> PONG` / `<id> QTIMEOUT` | fast liveness probe (250 ms, no retry) — the dashboard's adjustable "live check" poll uses this |
| `REQ <id> <verb…>` | `<id> <reply>` / `<id> TIMEOUT` | relay a robot verb (table 2) |
| `ALL <verb…>` | `<id> <reply>` per responder, then `ALL DONE` | broadcast a verb. The reply window is sized per verb: 0.5 s for instant ones (`PING`, `IMU?`, `SD?`, `CFG`, `ARM`, …), the action time + 0.6 s for `M<n> PULSE` / `LED TEST` / `LED SHOW` / `SDTEST`, and 3.2 s for anything else (`SELFTEST`, `SDINFO`, `TARE`) |
| `BASE PING` | `BASE PONG` | base node alive |
| `BASE MAC` | `BASE MAC xx:xx:xx:xx:xx:xx` | |
| `BASE IMU` | `BASE IMU ax ay az gx gy gz tempC \|a\| t_ms epoch` / `BASE IMU FAIL` | base's own MPU6050, calibration offsets applied; `\|a\|` = total acceleration magnitude; `t_ms` = base `millis()` when the sample was read, `epoch` = that instant on the base wall clock (`<sec>.<ms>`, `0` = not set yet) |
| `BASE CAL` | `BASE CAL OK ax ay az gx gy gz` / `BASE CAL FAIL` | calibrate the base's own IMU — hold the base still; same bias removal as robot `TARE`, persisted to NVS. ~1 s |
| `BASE STREAM [ON\|OFF]` | `BASE STREAM ON\|OFF`, then a `BASE IMU …` line at ~15 Hz while ON (sampled on its own core and queued, so a busy relay delays lines but never drops or mis-times them) / `BASE STREAM FAIL no imu` | live base IMU feed for the dashboard plot / microgravity banner; refuses to turn on if the base's own IMU didn't initialize (check with `BASE IMU`) |
| `LINKSTATS [RESET]` | `LINKSTATS rx=… txframes=… txcbfail=… retx=… relfail=… ringdrop=… maxwait=… heap=…` | the base's own `now_link` counters since boot / last reset. `RESET` zeroes them (`LINKSTATS RESET OK`) |
| `LINKTEST <id> [count] [intervalMs] [pad]` | `LINKTEST START …`, periodic `LINKTEST PROG sent=… recv=… lost=…`, then `LINKTEST DONE id=… sent=… recv=… lost=… loss=… rtt_ms min/mean/p50/p90/p95/p99/max … retx=… txcbfail=… ringdrop=… relfail=… maxconsec=…` | rigorous link probe — `count` single-shot `LPING`/`LPONG` round-trips to one robot (no `now_link` retransmit, so loss and latency are measured not masked). `pad` inflates the request by N bytes to test frame-size sensitivity. Defaults: count 100, interval 20 ms, pad 0. `LINKTEST ERR bad id` if the id is unknown. Blocks the base serial loop for the run |
| `TIME SET <epoch>` | `TIME OK <epoch>` | set the base wall clock (unix seconds with ms, `<sec>.<ms>`; a plain `<sec>` also works). Sent by `main.py` on connect, whenever the base reboots, and every 30 s. The base rebroadcasts it to the fleet as `TIMESET <sec>.<ms>` immediately and every ~5 s |
| `BASE TIME` | `BASE TIME <epoch>` | base's current wall clock (`0` = not set yet) |

`<id> TIMEOUT` means the base got no reply within its window (robot off, out of
range, or wedged).

### 2. Robot verbs — carried inside `REQ` / `ALL`

Each verb produces exactly **one** reply line. Verbs that act (motors, LED,
SDTEST, TARE, SELFTEST) run to completion on the robot *before* replying, so the
base waits up to ~2.6 s for those.

| Verb | Reply | Meaning |
|------|-------|---------|
| `PING` | `PONG` | comms |
| `ID?` | `ID <id> <mac> <name>` | identity |
| `IMU?` | `IMU <ax> <ay> <az> <gx> <gy> <gz> <tempC>` / `IMU FAIL` | one MPU6050 sample, SI units (m/s², °/s), offsets applied |
| `TARE` | `TARE OK <ax> <ay> <az> <gx> <gy> <gz>` / `TARE FAIL` | calibrate the IMU: hold the robot still (any orientation), removes sensor bias so `\|a\|` reads ≈ 9.81 m/s² at rest. Reply carries the stored offsets. ~1 s |
| `SD?` | `SD OK <freeMB> <totalMB>` / `SD FAIL <why>` | card mounted + capacity |
| `SDTEST` | `SDTEST OK <bytes> <ms>` / `SDTEST FAIL <why>` | write a scratch file, read it back, delete |
| `SDINFO` | `SDINFO OK type=<SDHC\|SDSC\|MMC> card=<MB> total=<MB> used=<MB> free=<MB> sess=<name> files=<n> sesskb=<KB> wr=<KB/s> errs=<n> log=<0\|1>` / `SDINFO FAIL <nosd\|running>` | full card report: capacity, free space, current session folder contents, a 32 KB write-speed test (`wr`), card errors since boot. Refused mid-run. Dashboard: *Calibration › SD cards* |
| `M<n> PULSE <duty> <ms>` | `M<n> OK <ms>` | n: 1 = flywheel Z, 2 = flywheel X, 3 = thruster. duty −255…255, ms capped at 2000. Robot runs the pulse then replies |
| `M <m1> <m2> <m3>` | `M SET <m1> <m2> <m3>` | set all three motors directly, **no timeout** — use `STOP` / `BRAKE` to halt. For the dashboard's Motor control section |
| `BRAKE` | `BRAKE OK` | all motors off |
| `STOP` | `STOP OK` | all motors off |
| `LED TEST` | `LED OK` | strip cycles R → G → B → idle |
| `LED SHOW [n]` | `LED SHOW <n> saved=<n>` | optionally set brightness (**not** persisted), then hold every status colour side by side for ~1.2 s — the only real way to judge a brightness. Dashboard: **Test** |
| `BRIGHT` | `BRIGHT <live> saved=<n>` | current brightness and the value it boots at |
| `BRIGHT <1-255>` | `BRIGHT <live> saved=<n>` | apply now, **not** persisted — a power-cycle reverts it |
| `BRIGHT <1-255> SAVE` | `BRIGHT <live> saved=<n>` | apply **and** write to NVS as the power-on default. Dashboard: **Set as default** |

Brightness is clamped to ≥ 1, because a powered robot must always show
something — that is the whole point of the alive LED. It also scales every
colour, so it decides how distinguishable the status hues are: the armed LED's
magenta/yellow distinction collapses at very low settings. Dashboard:
*Calibration › Optional › LEDs*.
| `BATT?` | `BATT <volts> <pct>` / `BATT NA` | pack voltage; `NA` until a divider is wired to `BATT_PIN` |
| `SELFTEST` | `SELFTEST PASS <n>/3` / `SELFTEST FAIL <n>/3` | onboard IMU + SD + motor-driver init |
| `LPING <seq> [pad]` | `LPONG <seq>` | link-test round-trip (issued by `LINKTEST`, not usually by hand). `pad` bytes on the request are ignored |
| `LINKSTATS [RESET]` | `LINKSTATS rx=… txcbfail=… retx=… relfail=… ringdrop=… maxwait=… heap=…` | the robot's own `now_link` counters; `RESET` zeroes them |

### 3. Flight-experiment verbs (slice 1: config + time)

Autonomy design: `docs/robot-autonomy-design.md`. Carried inside `REQ` / `ALL`
like the checkout verbs.

| Verb | Reply | Meaning |
|------|-------|---------|
| `CFG <k=v …>` | `CFG OK <seq>` / `CFG ERR <why>` | set + persist (NVS `expcfg`) the per-parabola config, then **arm**. Keys: `seq` `enter`(g) `exit`(g) `nin` `nout` `maxms` `gapms` `reps` `rearm`(0\|1) `name=<preset>` `steps=m1:m2:m3:ms,…` (each step sets all three motors for `ms` 1–20000; ≤ 8 steps; `reps=0` loops the list until the run ends; `rearm=1` stays armed after a normal run; `name` = which dashboard program this is, `[A-Za-z0-9_-]` ≤ 11 chars, reported back by `CFGSTAT`). Unspecified keys keep their current value. Survives a robot power-cycle |
| `CFGSTAT` | `CFGSTAT seq=<n> armed=<0\|1> ready=<0\|1> wait=<ms> state=<IDLE\|ARMED\|RUNNING> runs=<n> steps=<n> reps=<n> rearm=<0\|1> enter=<g> exit=<g> t=<epoch> prog=<name>` | current config + autonomy state; `t` = robot wall clock (`0` = not synced yet); `prog` = the `name` from the last `CFG` (`default` = the compiled-in config, `unnamed` = a `CFG` sent without a name). **`armed=1` does not mean it will fire** — for `gapms` after a run the trigger is evaluated and discarded. `ready=1` is the one that means a drop right now starts a run; `wait` is the ms left on the lockout |
| `ARM` / `DISARM` | `ARM OK` / `DISARM OK` | arm / cancel using the stored config. **Every power-up starts ARMED**, so `DISARM` lasts only until the robot is switched off. **`ARM` clears any `gapms` lockout**: that lockout guards *automatic* re-arming after a run, and must not override someone deliberately arming the robot. `CFG` without `arm=0` does the same |
| `GO` | `GO OK` | force the sequence to run **now**, bypassing the IMU trigger (from any state) |
| `GO MANUAL` | `GO OK` | like `GO`, but for bench testing on the ground: ignores the \|a\| > `exit` end condition, so the run ends only on sequence complete, `maxms`, `STOP` or `ABORT`. Logged as `RUN START trig=manual-timed`. Dashboard: the **manual (ignore g-exit)** checkbox next to Go |
| `ABORT` | `ABORT OK` | disarm + stop; not counted as a run |

### On-board logging + file access

Logging is **entirely local to the robot** — none of these verbs are needed for
it to happen, and a robot that never hears the base still records a full flight.
See `docs/robot-autonomy-design.md` for the file layout.

| Verb | Reply | Meaning |
|------|-------|---------|
| `SESSION` | `SESSION <name> boot=<n> runs=<n> log=<0\|1> sd=<0\|1> errs=<n>` | current log folder and card status |
| `SESSION <name>` | as above | switch to `/<name>` and **persist it in NVS**, so it survives a power-cycle and only needs setting once per experiment. Sanitised to `[A-Za-z0-9_-]`. Dashboard: *Experiment › Data › Set on fleet* |
| `LOG ON` / `LOG OFF` | `LOG ON` / `LOG OFF` | stop/start writing to the card; the experiment itself is unaffected either way |
| `MARK <text>` | `MARK OK` | write an operator annotation into the events file (and the open run file) |
| `LS [dir] [idx]` | `L <idx> <n> <more> <name>:<size> …` | list a folder; `idx` pages a listing too long for one frame. `dir` defaults to the session folder |
| `SIZE <path>` | `SIZE <bytes>` / `SIZE ERR <why>` | file length in bytes |
| `CRC <path>` | `CRC <crc32> <bytes>` / `CRC ERR <why>` | whole-file CRC-32 (IEEE, identical to Python's `zlib.crc32`). The dashboard checks every download against this before the file is allowed to exist under its real name |
| `RD <path> <off>` | `D <off> <n> <base64>` / `RD ERR <why>` | read 165 bytes at an offset; `n=0` means EOF. Idempotent, so a dropped frame costs one re-request and can't corrupt the transfer |
| `RM <path>` | `RM OK` / `RM ERR <why>` | delete; refuses a file that is currently open |

**Card safety.** FAT has no file locking, so opening a second handle on a file
the robot still holds open for writing can corrupt the card. None of the verbs
above will ever do that:

- while a run is in progress they all answer `<verb> ERR running` — the card
  belongs to the run, and logging never competes with a download;
- the open run file answers `<verb> ERR busy` until the run ends;
- the events file, which stays open for the whole boot, is **closed** before it
  is read and reopened in append mode by the next event — nothing is lost,
  because events are flushed as they are written.

Reads never modify the card, so an interrupted, repeated or abandoned transfer
cannot damage or lose anything on it.

Throughput is roughly 4–10 KB/s (one round trip per 165 bytes), so pulling a
20 s run file takes tens of seconds — fine for checking a run between parabolas,
but **pull the card** for a whole flight's data.

**Autonomy:** an `ARMED` robot samples its IMU at ~100 Hz; when \|a\| stays below
`enter` (g) for `nin` samples (and the `gapms` lockout has passed) it enters
`RUNNING`, walks `steps` (looping while `reps=0`), and ends on: sequence
complete, \|a\| back above `exit` for `nout` samples, `maxms` elapsed, or `STOP`.
It ends **disarmed** unless `rearm=1`, which re-arms after any end except an
operator `STOP` / `ABORT` (so `done` / `exit` / `maxms` all re-arm) — it fires
on every drop. A power-cycle always comes back **armed**, whatever the state before it. While running the robot pushes
`RUN START trig=<imu\|manual> seq=<n>` and
`RUN END reason=<done\|exit\|timeout\|stop\|abort> ms=<n> runs=<n> armed=<0\|1>`
to the base (printed `<id> RUN …`).
| `TIME <epoch>` | `TIME OK` | targeted wall-clock set |
| `TIMESET <epoch>` | *(silent)* | periodic broadcast from the base, `<sec>.<ms>` (or `<sec>`) — sets the clock, no reply. Corrections under 20 ms are ignored and none is applied mid-run (it waits for the run to end), so a run file's epoch column never jumps |
| `TIME?` | `TIME <epoch>` | read the robot wall clock, `<sec>.<ms>` (`0` = unset). Robots also send this to the base once at boot |
| `ISTREAM ON [hz]` | `ISTREAM ON <hz>` / `ISTREAM FAIL no imu` | start pushing `ISTREAM ax ay az gx gy gz \|a\|` (m/s², offsets applied) to the base at ~hz (default 50, max 200). Fire-and-forget; base prints `<id> ISTREAM …`. For drop-test verification |
| `ISTREAM OFF` | `ISTREAM OFF` | stop the stream |

Default config (compiled into `agent.cpp`, used until a `CFG` is pushed):
`enter=0.25 exit=0.40 nin=5 nout=8 maxms=25000 gapms=1000 reps=0 steps=150:0:0:2000,0:0:0:1000,0:150:0:2000,0:0:0:1000,0:0:150:2000,0:0:0:1000`
— each motor 2 s with a 1 s gap, looped until microgravity ends. Small `nin`/`nout`
so a ~0.4 s drop test also triggers it. Robots power up **armed**, so even a robot that has never
heard from the dashboard fires this on a drop.

**Robot status LEDs** (7-LED strip, idx 0 = bottom; a status light is always lit):
idx 6 alive (white) · 5 IMU · 4 SD · 3 next drop (yellow = will fire, orange = running,
magenta = armed but in lockout, off = disarmed) · 2/1/0 = M3/M2/M1 driven (blue).
Green = ok, red = fail.

Example dashboard exchange:

```
-> REQ 3 IMU?
<- 3 IMU 0.021 -0.004 9.793 0.001 -0.002 0.000 24.3
-> ALL M1 PULSE 110 900
<- 2 M1 OK 900
<- 3 M1 OK 900
<- ALL DONE
```

## Dashboard

A numbered workflow, plus an **Optional** group for advanced/manual control.
Every section is collapsible (state remembered per browser) with its quick
buttons in the header, so nothing requires expanding to operate. **No test
anywhere asks the operator a Yes/No question** — every result comes straight
from the robot's own acknowledgement; for LED/motor checks you just watch the
hardware while the pass/fail records itself.

**1 · Base check** — Check / Calibrate / **Stream ▶** (toggles `BASE STREAM`). A
✓/✗ mark next to **Check** turns green only when ping + MAC + IMU all come back
good. While streaming, a live plot of the base IMU (channels toggleable,
default `|a|`, y axis fixed −20…20).

The **sticky top bar** carries two status chips: the **parabola phase** from
base `|a|` — **1 G** / **▲ Hyper-G** (>~13.5 m/s², the pull-up/out) / **●
Microgravity** (<~2.5 m/s², freefall), each with hysteresis — and **robots
online** (their names, or a count past three).

**2 · Test fleet** — runs against **every online robot at once** via
`ALL <verb>`, graded automatically, results in a robot × test grid (name-first,
`Z#` on the side). Rescan robots lives here too.
- **Test all peripherals** / **Test (no motors)** — combo buttons that run the
  individual tests below in sequence (the second skips Motors).
- **Comms** → `ALL PING` — pass if the robot answers `PONG`.
- **IMU** → `ALL IMU?` — pass if `|a| = √(ax²+ay²+az²)` is 9.0–10.6 m/s² at rest.
- **SD** → `ALL SDTEST` — pass if `SDTEST OK`.
- **LED** → `ALL LED TEST` — pass if `LED OK`. Watch the strips.
- **Motors** → `ALL M1/M2/M3 PULSE 110 900` — pass if the robot acknowledged
  all three (`n/3`). Watch the robots.

**Optional** (closed by default):
- **Single robot** — pick one robot, then **Test all** / **No motors** run the
  same checks against just it (comms, IMU, SD, LED, flywheel Z = M1,
  flywheel X = M2, thruster = M3). **Calibrate IMU** → `TARE`.
- **Motor control** — set M1/M2/M3 directly on one robot or All (`M <m1> <m2>
  <m3>`, no timeout); **Stop** / **Stop all**.
- **Serial** — raw command box + full line log, for anything not on a button.

The robot's 7-LED strip also shows live status: top two LEDs yellow = IMU OK /
SD OK; bottom three green while M1 / M2 / M3 are running.

`BATT?` and `SELFTEST` still exist on the robot (see table 2) but aren't
surfaced as dashboard cards — run them from the Serial box if needed.

## Safety

- The dashboard sends `REQ <id> STOP` on robot select and on **Reset**.
- Checkout motor pulses are short and low-duty (flywheels 110 / 400 ms,
  thruster 130 / 500 ms). The robot firmware hard-caps `ms` at 2000 regardless.

## ESP-NOW framing (for reference)

`now_link.h` wraps every packet in a 12-byte header: `magic, version, type,
flags, srcId, dstId, subType, reqId, len`. The checkout uses only the TEXT
request/reply type. Reliable sends carry `WANT_ACK` and retransmit if no ACK
comes back; `requestText()` ACK-probes fast, then waits for the reply line.
Binary/typed messages, telemetry streaming, and chunked file transfer are
documented extension points on the same header — not used by checkout.

## Commanded maneuver (safety-filtering branch): EVADE / TURN / BURN

The laptop's evade filter (reconstruction repo, `safety/evade_filter.py`)
orders one robot to slew to a new heading with a flywheel and then fire the
thruster. The robot does not know world headings: the laptop sends "flywheel
`w`, signed angle" and the robot measures the angle it really turns by
integrating its gyro. Non-blocking (stepped from the 100 Hz IMU loop), so
`SGATE`, `STOP` and the 600 ms deadman keep working during the maneuver.

```
REQ <id> EVADE <w> <deg> <burn_ms> [wpwm] [tpwm]   slew, stop, burn      (wpwm 200, tpwm 150)
REQ <id> TURN  <w> <deg> [wpwm]                    slew + stop only (calibration)
REQ <id> BURN  <ms> [tpwm]                         thruster only, non-blocking (unlike M3 PULSE)
REQ <id> EVADE?                                    phase, angle so far, last result
REQ <id> EVCFG lead=<deg> rate=<deg/s> slewmax=<ms> stopmax=<ms> stop=0|2
```

Phases: **SLEW** — flywheel `w` at ±wpwm until the integrated angle passes
|deg| − lead (or `slewmax`, default 3000 ms); **STOP** — `stop=2` (default)
reverses the wheel until the body rate is under `rate` (10 °/s), because in
free space the body keeps turning as long as the wheel spins; `stop=0` just
cuts the wheel (bench, friction); `stopmax` (1500 ms) caps it; **BURN** —
M3 at tpwm for `burn_ms` (≤ 5000).

Immediate reply: `EVADE OK n=<count> w= deg= burn_ms= wpwm= tpwm= t=<robot millis> epoch=<clock>`
(`TURN OK` / `BURN OK` likewise; `... ERR gated|drifter|wheel|nothing to do`).
On completion the robot sends the base one unsolicited line, which the base
prints:

```
EVADE DONE id=<id> n=<count> reason=<ok|gate|stop|slewmax|override> w= deg_cmd= deg=
           slew_ms= stop_ms= burn_ms= ax= ay= az= rate= total_ms=
```

`deg` is the total rotation (deg), `ax/ay/az` the integrated gyro angle per
IMU axis — which axis moves tells you which body axis flywheel `w` turns;
`deg − deg_cmd` is the overshoot (set `lead` to cancel it); `slew_ms` and
`stop_ms` are the reorientation time the safety filter assumes (1.0 s today).
A maneuver ends early with `reason=gate` when the safety gate closes (veto or
deadman), `stop` on STOP/BRAKE/ABORT, `override` when a newer maneuver
command arrives. During a maneuver `M`, `M<n> PULSE` answer `ERR maneuver`;
during a RUN the step list keeps walking and the step is re-driven when the
maneuver ends. Everything is logged on the card (`MNV_START` / `MNV_END`
events, run rows carry the motor PWMs).
