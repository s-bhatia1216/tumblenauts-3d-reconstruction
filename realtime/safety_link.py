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


def wire_id(robot_name):
    """ESP-NOW id for a flight robot name like 'Barbie (Z6)' -> 6; None if unknown."""
    m = _ZID.search(robot_name)
    return int(m.group(1)) if m else None


def mask_of(allowed_names):
    """SAFETY mask with the bit set for every allowed robot (unknown names skipped)."""
    mask = 0
    for name in allowed_names:
        rid = wire_id(name)
        if rid and 1 <= rid <= 32:
            mask |= 1 << (rid - 1)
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
        if not m or not (1 <= self.my_id <= 32):
            return
        seq, mask = int(m.group(1)), int(m.group(2), 16)
        # a delayed retransmit (at most a few dozen seq old, given the 200 ms
        # rebroadcast and 600 ms deadman) must not overwrite a newer verdict;
        # a bigger backwards jump is a rebooted base and is accepted
        if seq >= self.seq or self.seq - seq > 50:
            self.seq = seq
            self.allowed = bool((mask >> (self.my_id - 1)) & 1)
            self.last_ms = now_ms

    def open(self, now_ms):
        """True = motors may run (gate open)."""
        return (not self.mode) or (self.allowed and self.last_ms is not None
                                   and now_ms - self.last_ms < SAFE_TIMEOUT_MS)
