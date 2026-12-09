"""Wire protocol between the laptop safety filter and the fleet (safety-filtering branch).

One line per control period, laptop -> base over USB serial:

    SAFETY <maskhex>\n        bit (id-1) set = robot id may thrust
    SAFETY OFF\n              end of stream: base sends one all-coast gate, then
                              goes quiet and every gated robot coasts on its deadman

The base relays each line to the fleet as a broadcast "SGATE <seq> <maskhex>"
and re-broadcasts the latest mask every 200 ms while fresh. On the robot,
SAFE ON arms the gate: motors run only while the latest SGATE allows this
robot AND is younger than SAFE_TIMEOUT_MS (deadman) — so a dead laptop, dead
base or lost link means coast, never "keep doing whatever was last allowed".

This module is the single home of those constants and encodings on the laptop
side; AgentGate and BaseRelay are line-by-line mirrors of the firmware logic
(src/agent.cpp, src/base.cpp on the safety-filtering branch of
tumblenauts-firmware), used by test_safety_link.py to check the protocol's
semantics end to end without hardware.
"""
import re

SAFE_TIMEOUT_MS = 600     # robot deadman (agent.cpp SAFE_TIMEOUT_MS)
SAFETY_FRESH_MS = 1000    # base stops relaying after this much laptop silence
SAFETY_REBCAST_MS = 200   # base keepalive period while fresh

_ZID = re.compile(r"\(Z(\d+)\)")
_LIPO = re.compile(r"Lipo-(\d+)", re.I)
LIPO_ID_BASE = 100          # firmware mac.h: the number on a LiPo robot + 100


WIRE_ID_OVERRIDES = {}      # robot name (as the tracker reports it) -> ESP-NOW id; see register_wire_ids


def register_wire_ids(mapping):
    """Name -> id for robots whose tracker name carries no id, e.g. the lab tag map
    robots.json ('Robot B (tags 3-5)' -> 102 when that robot is Lipo-2)."""
    WIRE_ID_OVERRIDES.update({k: int(v) for k, v in mapping.items()})


def wire_id(robot_name):
    """ESP-NOW id for a robot name: 'Barbie (Z6)' -> 6, 'Lipo-2' -> 102, a registered
    override, else None."""
    if robot_name in WIRE_ID_OVERRIDES:
        return WIRE_ID_OVERRIDES[robot_name]
    m = _ZID.search(robot_name)
    if m:
        return int(m.group(1))
    m = _LIPO.search(robot_name)
    return LIPO_ID_BASE + int(m.group(1)) if m else None


def wire_bit(rid):
    """SGATE mask bit for an id: ids 1..16 -> bits 0..15 (ZeroG fleet), ids 101..116 ->
    bits 16..31 (LiPo bench fleet); None if the id cannot be gated (agent.cpp)."""
    if rid is None:
        return None
    if 1 <= rid <= 16:
        return rid - 1
    if LIPO_ID_BASE + 1 <= rid <= LIPO_ID_BASE + 16:
        return 16 + (rid - LIPO_ID_BASE - 1)
    return None


def mask_of(allowed_names):
    """SAFETY mask with the bit set for every allowed robot (unknown names skipped)."""
    mask = 0
    for name in allowed_names:
        bit = wire_bit(wire_id(name))
        if bit is not None:
            mask |= 1 << bit
    return mask


def encode_safety(mask):
    return f"SAFETY {mask:X}\n"


class BaseRelay:
    """Mirror of the base node's SAFETY -> SGATE relay (base.cpp)."""

    def __init__(self):
        self.seq = 0
        self.mask = 0
        self.rx_ms = None   # when the last laptop SAFETY line arrived; None = never/OFF
        self.tx_ms = -10 ** 9

    def _bcast(self, now_ms):
        self.seq += 1
        self.tx_ms = now_ms
        return f"SGATE {self.seq} {self.mask:X}"

    def on_serial(self, line, now_ms):
        """One laptop line -> the SGATE broadcast it causes (or None)."""
        line = line.strip()
        if not line.upper().startswith("SAFETY"):
            return None
        arg = line[6:].strip()
        if arg.upper() == "OFF":
            self.mask, self.rx_ms = 0, None
            return self._bcast(now_ms)
        try:
            self.mask = int(arg, 16)
        except ValueError:
            return None
        self.rx_ms = now_ms
        return self._bcast(now_ms)

    def tick(self, now_ms):
        """Keepalive re-broadcast, exactly as commTask does it."""
        if (self.rx_ms is not None and now_ms - self.rx_ms < SAFETY_FRESH_MS
                and now_ms - self.tx_ms >= SAFETY_REBCAST_MS):
            return self._bcast(now_ms)
        return None


class AgentGate:
    """Mirror of one robot's safety gate (agent.cpp)."""

    def __init__(self, my_id):
        self.my_id = my_id
        self.mode = False      # SAFE ON/OFF
        self.allowed = False
        self.last_ms = None
        self.seq = 0

    def on_sgate(self, line, now_ms):
        m = re.match(r"SGATE (\d+) ([0-9A-Fa-f]+)$", line.strip())
        bit = wire_bit(self.my_id)
        if not m or bit is None:
            return
        seq, mask = int(m.group(1)), int(m.group(2), 16)
        # a delayed retransmit (at most a few dozen seq old, given the 200 ms
        # rebroadcast and 600 ms deadman) must not overwrite a newer verdict;
        # a bigger backwards jump is a rebooted base and is accepted
        if seq >= self.seq or self.seq - seq > 50:
            self.seq = seq
            self.allowed = bool((mask >> bit) & 1)
            self.last_ms = now_ms

    def open(self, now_ms):
        """True = motors may run (gate open)."""
        return (not self.mode) or (self.allowed and self.last_ms is not None
                                   and now_ms - self.last_ms < SAFE_TIMEOUT_MS)


# ---------------------------------------------------------------- maneuvers
# Commanded maneuver, laptop -> base -> one robot (agent.cpp, same branch):
#
#     REQ <id> EVADE <w> <deg> <burn_ms> [wpwm] [tpwm]   slew with flywheel w by
#                                                         deg (signed), stop, burn
#     REQ <id> TURN <w> <deg> [wpwm]                      slew + stop only
#     REQ <id> BURN <ms> [tpwm]                           thruster only
#     REQ <id> EVADE?                                     phase / angle so far
#     REQ <id> EVCFG lead=<deg> rate=<deg/s> slewmax=<ms> stopmax=<ms> stop=0|2
#
# The robot replies at once ("EVADE OK n=.. w=.. deg=.. burn_ms=.. t=<millis>
# epoch=..") and, when the maneuver ends, sends the base an unsolicited result
# line ("EVADE DONE id=.. n=.. reason=.. deg_cmd=.. deg=.. slew_ms=.. stop_ms=..
# burn_ms=.. ax=.. ay=.. az=.. rate=..") that the base prints. The robot
# measures its own rotation by integrating the gyro; ax/ay/az per IMU axis
# tell the bench which body axis each flywheel turns. A maneuver ends early
# (reason gate/stop/override) when the safety gate closes, on STOP/BRAKE/ABORT,
# or when a newer maneuver command arrives.
EVADE_WPWM = 200            # agent.cpp defaults when the optional fields are omitted
EVADE_TPWM = 150
EVADE_SLEWMAX_MS = 3000     # EVCFG slewmax
EVADE_STOPMAX_MS = 1500     # EVCFG stopmax
EVADE_STOP_RATE_DPS = 10.0  # EVCFG rate
EVADE_BURN_MAX_MS = 5000

_KV = re.compile(r"(\w+)=([^\s]+)")


def encode_evade(robot_id, wheel, deg, burn_ms, wpwm=None, tpwm=None):
    """'REQ <id> EVADE ...' line; wheel 1 or 2, deg signed, burn_ms 0..5000."""
    if wheel not in (1, 2):
        raise ValueError("wheel must be 1 or 2")
    burn_ms = int(min(max(burn_ms, 0), EVADE_BURN_MAX_MS))
    s = f"REQ {int(robot_id)} EVADE {wheel} {float(deg):.1f} {burn_ms}"
    if wpwm is not None or tpwm is not None:
        s += f" {int(wpwm if wpwm is not None else EVADE_WPWM)}"
        if tpwm is not None:
            s += f" {int(tpwm)}"
    return s + "\n"


def encode_turn(robot_id, wheel, deg, wpwm=None):
    if wheel not in (1, 2):
        raise ValueError("wheel must be 1 or 2")
    s = f"REQ {int(robot_id)} TURN {wheel} {float(deg):.1f}"
    return s + (f" {int(wpwm)}" if wpwm is not None else "") + "\n"


def encode_burn(robot_id, ms, tpwm=None):
    ms = int(min(max(ms, 0), EVADE_BURN_MAX_MS))
    s = f"REQ {int(robot_id)} BURN {ms}"
    return s + (f" {int(tpwm)}" if tpwm is not None else "") + "\n"


def parse_maneuver_line(line):
    """Robot reply or result line -> dict, or None if it is not one.

    'EVADE OK ...' / 'TURN OK ...' / 'BURN OK ...'  -> {"kind": "ok", "verb": ..., fields}
    'EVADE DONE id=..'                             -> {"kind": "done", fields}
    '<verb> ERR <why>'                             -> {"kind": "err", "verb", "why"}
    Numeric fields are converted; 'reason' stays a string.
    """
    line = line.strip()
    if line.startswith("base: "):
        line = line[6:]
    m = re.match(r"(EVADE|TURN|BURN) (OK|DONE|ERR)\b(.*)", line)
    if not m:
        return None
    verb, kind, rest = m.groups()
    if kind == "ERR":
        return {"kind": "err", "verb": verb, "why": rest.strip()}
    out = {"kind": kind.lower(), "verb": verb}
    for k, v in _KV.findall(rest):
        try:
            out[k] = float(v) if "." in v else int(v)
        except ValueError:
            out[k] = v
    return out


class AgentManeuver:
    """Mirror of the robot's maneuver state machine (agent.cpp mnv*), fed with a
    body-rate model instead of a gyro: rate_dps(ms_in_slew) while the wheel
    drives, decaying at stop_decay_dps2 once the wheel is reversed/cut. Used
    by test_safety_link.py to check the phase logic and the gate/abort paths."""

    def __init__(self, gate, rate_dps=90.0, stop_decay_dps2=400.0, lead_deg=0.0,
                 stop_rate=EVADE_STOP_RATE_DPS, slewmax_ms=EVADE_SLEWMAX_MS, stopmax_ms=EVADE_STOPMAX_MS):
        self.gate = gate
        self.rate_dps, self.decay, self.lead = rate_dps, stop_decay_dps2, lead_deg
        self.stop_rate, self.slewmax, self.stopmax = stop_rate, slewmax_ms, stopmax_ms
        self.phase = "NONE"
        self.motor = {1: 0, 2: 0, 3: 0}
        self.count = 0
        self.last = None

    @property
    def active(self):
        return self.phase != "NONE"

    def start(self, wheel, deg, burn_ms, now_ms, wpwm=EVADE_WPWM, tpwm=EVADE_TPWM):
        if not self.gate.open(now_ms):
            return "ERR gated"
        if self.active:
            self._end("override", now_ms)
        self.count += 1
        self.wheel, self.deg, self.burn_ms = wheel, deg, burn_ms
        self.wpwm, self.tpwm = wpwm, tpwm
        self.angle = 0.0
        self.rate = 0.0
        self.reason = "ok"
        self.t0 = self.phase_t0 = now_ms
        self.slew_ms = self.stop_ms = 0
        if deg != 0:
            self.phase = "SLEW"
            self.motor[wheel] = wpwm if deg > 0 else -wpwm
        elif burn_ms > 0:
            self.phase = "BURN"
            self.motor[3] = tpwm
        else:
            return "ERR nothing to do"
        return f"OK n={self.count}"

    def _set(self, m, v):
        # setMotor backstop: a closed gate turns every write into coast
        self.motor[m] = 0 if (v != 0 and not self.gate.open(self._now)) else v

    def _end(self, reason, now_ms):
        self._now = now_ms
        self._set(self.wheel, 0)
        self._set(3, 0)
        burn_done = now_ms - self.phase_t0 if self.phase == "BURN" else 0
        self.last = {"kind": "done", "n": self.count, "reason": reason, "deg_cmd": self.deg,
                     "deg": round(self.angle, 1), "slew_ms": self.slew_ms, "stop_ms": self.stop_ms,
                     "burn_ms": burn_done}
        self.phase = "NONE"

    def abort(self, why, now_ms):
        if self.active:
            self._end(why, now_ms)

    def tick(self, now_ms, dt_ms=10):
        """One IMU period. The gate edge (agent loop()) aborts a maneuver first."""
        self._now = now_ms
        if self.active and not self.gate.open(now_ms):
            self._end("gate", now_ms)
            return
        if not self.active:
            return
        dt = dt_ms / 1000.0
        if self.phase == "SLEW":
            self.rate = self.rate_dps
        else:
            self.rate = max(0.0, self.rate - self.decay * dt)
        self.angle += self.rate * dt
        in_phase = now_ms - self.phase_t0
        if self.phase == "SLEW":
            if self.angle >= abs(self.deg) - self.lead or in_phase >= self.slewmax:
                if in_phase >= self.slewmax and self.angle < abs(self.deg) - self.lead:
                    self.reason = "slewmax"
                self.slew_ms = in_phase
                self.phase, self.phase_t0 = "STOP", now_ms
                self._set(self.wheel, -self.motor[self.wheel])
        elif self.phase == "STOP":
            if self.rate <= self.stop_rate or in_phase >= self.stopmax:
                self.stop_ms = in_phase
                self._set(self.wheel, 0)
                if self.burn_ms == 0:
                    self._end(self.reason, now_ms)
                else:
                    self.phase, self.phase_t0 = "BURN", now_ms
                    self._set(3, self.tpwm)
        elif self.phase == "BURN":
            if in_phase >= self.burn_ms:
                self._end(self.reason, now_ms)
