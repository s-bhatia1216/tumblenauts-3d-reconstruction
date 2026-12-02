"""Loopback test of the safety link, no hardware needed.

Drives the real laptop-side encoder through a pty "serial port" into Python
mirrors of the base relay and robot gate (realtime/safety_link.py mirrors
src/base.cpp and src/agent.cpp of the firmware's safety-filtering branch), and
checks the semantics the hardware demo depends on:

  masks        the right bit per fleet id, unknown names ignored
  gating       SAFE OFF robots never gated; SAFE ON follows the mask
  deadman      silence > 600 ms coasts a gated robot, keepalive prevents it
  staleness    a delayed SGATE retransmit cannot overwrite a newer verdict,
               a base reboot (seq restart) is accepted
  resume       a reopened gate reopens, OFF line coasts everyone
  end to end   a converging two-robot scene through the real CoastFilter
               produces coast masks before the robots get close

Run:  python realtime/test_safety_link.py
"""
import os
import pty
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "realtime"))
from common import Bounds  # noqa: E402
from command_bridge import BridgeFilter, LiveState  # noqa: E402
from safety_link import (AgentGate, BaseRelay, SAFE_TIMEOUT_MS,  # noqa: E402
                         SAFETY_REBCAST_MS, encode_safety, mask_of, wire_id)

PASS = 0


def check(name, cond):
    global PASS
    assert cond, f"FAIL: {name}"
    PASS += 1
    print(f"  ok  {name}")


def test_masks():
    check("wire ids parse", wire_id("Barbie (Z6)") == 6 and wire_id("Midnight (Z1)") == 1)
    check("unknown name ignored", wire_id("Robot A (tags 0-2)") is None)
    m = mask_of(["Barbie (Z6)", "Pembroke (Z3)", "Robot A (tags 0-2)"])
    check("mask bits", m == (1 << 5) | (1 << 2))
    check("encoding", encode_safety(m) == "SAFETY 24\n")


def test_pty_roundtrip():
    """The encoder's bytes, through a real pty device, parse into the base's
    broadcast. (Plain fd I/O: pyserial's tcdrain hangs on a macOS pty slave —
    a pty quirk; the USB CDC port on hardware drains normally.)"""
    master, slave = pty.openpty()
    os.write(slave, encode_safety(mask_of(["Barbie (Z6)"])).encode())
    line = os.read(master, 64).decode()
    base = BaseRelay()
    sgate = base.on_serial(line, now_ms=0)
    check("pty roundtrip -> SGATE", sgate == "SGATE 1 20")
    os.close(master)
    os.close(slave)


def test_gating_and_deadman():
    base = BaseRelay()
    z6, z3 = AgentGate(6), AgentGate(3)
    # SAFE OFF: never gated, whatever is broadcast
    sg = base.on_serial("SAFETY 4\n", 0)   # only Z3 allowed
    for g in (z6, z3):
        g.on_sgate(sg, 0)
    check("SAFE OFF ignores the gate", z6.open(1) and z3.open(1))
    # SAFE ON: mask decides
    z6.mode = z3.mode = True
    check("vetoed robot coasts", not z6.open(1))
    check("allowed robot runs", z3.open(1))
    # deadman: fresh keepalives keep the gate open, silence closes it
    t = 0
    while t < 2000:
        t += 100
        sg = base.on_serial("SAFETY 4\n", t) or base.tick(t)
        if sg:
            z3.on_sgate(sg, t)
    check("fresh stream stays open", z3.open(t))
    check("deadman closes after silence", not z3.open(t + SAFE_TIMEOUT_MS + 1))
    # keepalive: base rebroadcasts between laptop lines
    base2 = BaseRelay()
    g = AgentGate(3)
    g.mode = True
    g.on_sgate(base2.on_serial("SAFETY 4\n", 0), 0)
    rebroadcasts = [base2.tick(ms) for ms in range(0, 999, 50)]
    heard = [(ms, sg) for ms, sg in zip(range(0, 999, 50), rebroadcasts) if sg]
    check("keepalive cadence", len(heard) == 4 and heard[0][0] == SAFETY_REBCAST_MS)
    for ms, sg in heard:
        g.on_sgate(sg, ms)
    check("keepalive holds the gate open", g.open(heard[-1][0] + SAFE_TIMEOUT_MS - 1))
    check("base stops when the laptop dies", base2.tick(1500) is None)


def test_staleness_and_resume():
    base = BaseRelay()
    g = AgentGate(6)
    g.mode = True
    allow = base.on_serial("SAFETY 20\n", 0)    # Z6 allowed, seq 1
    coast = base.on_serial("SAFETY 0\n", 100)   # veto,      seq 2
    g.on_sgate(allow, 0)
    check("gate opens on allow", g.open(50))
    g.on_sgate(coast, 100)
    check("gate closes on veto", not g.open(150))
    g.on_sgate(allow, 200)                       # the allow frame again, delayed
    check("stale retransmit ignored", not g.open(250))
    # base reboot: seq restarts near 1. The first frame may fall inside the
    # small anti-retransmit window and be dropped, but the stream recovers
    # within a frame or two — long before the 600 ms deadman matters. A reboot
    # after a LONG session (large old seq) is accepted on the first frame.
    reboot = BaseRelay()
    g.on_sgate(reboot.on_serial("SAFETY 20\n", 300), 300)   # seq 1: inside the window, dropped
    g.on_sgate(reboot.on_serial("SAFETY 20\n", 400), 400)   # seq 2 >= old seq: accepted
    check("seq restart after base reboot recovers", g.open(450))
    g_long = AgentGate(6)
    g_long.mode = True
    g_long.seq = 6000                                       # hours-old session
    g_long.on_sgate("SGATE 1 20", 500)
    check("reboot after a long session accepted at once", g_long.open(550))
    # SAFETY OFF coasts everyone even before the deadman
    sg = reboot.on_serial("SAFETY OFF\n", 400)
    g.on_sgate(sg, 400)
    check("OFF line coasts immediately", not g.open(401))


def test_end_to_end_filter():
    """Two robots converging head-on: the real filter must coast them before
    they are close, and the mask on the wire must say exactly that."""
    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    filt = BridgeFilter(b, 2, arena=(1000.0, 1000.0, 1000.0))
    base = BaseRelay()
    gates = {"Barbie (Z6)": AgentGate(6), "Pembroke (Z3)": AgentGate(3)}
    for g in gates.values():
        g.mode = True
    robots = sorted(gates)
    v = 0.05  # m/s each, closing at 0.1 m/s
    open_at_far = coast_at_near = None
    blind_coast = None  # first tick, before the velocity estimator has fixes
    for k in range(0, 200):
        t = k * b.dt_ctrl
        gap = 2.0 - 2 * v * t
        p = np.array([[500.0 - gap / 2, 500.0, 500.0], [500.0 + gap / 2, 500.0, 500.0]])
        s = LiveState(t=t, p_hat=p, since_seen=np.zeros(2), tier=["trusted"] * 2,
                      heading=np.zeros((2, 3)), mode=np.zeros(2, int), firing=np.ones(2, bool))
        cmd = filt(None, s)
        allowed = [r for i, r in enumerate(robots) if cmd["thrust_allowed"][i]]
        sg = base.on_serial(encode_safety(mask_of(allowed)), int(t * 1000))
        for g in gates.values():
            g.on_sgate(sg, int(t * 1000))
        both_open = all(g.open(int(t * 1000)) for g in gates.values())
        if blind_coast is None:
            blind_coast = not both_open
        if both_open and open_at_far is None:
            open_at_far = gap
        if open_at_far is not None and not both_open and coast_at_near is None:
            coast_at_near = gap
    check("no velocity estimate yet -> conservative coast", blind_coast)
    check("filter allows thrust while far apart", open_at_far is not None and open_at_far > 1.5)
    check("filter coasts the pair as they converge",
          coast_at_near is not None and coast_at_near < open_at_far)
    print(f"      (blind start coasts; allowed from {open_at_far:.2f} m separation,"
          f" coasting again from {coast_at_near:.2f} m)")


if __name__ == "__main__":
    for fn in (test_masks, test_pty_roundtrip, test_gating_and_deadman,
               test_staleness_and_resume, test_end_to_end_filter):
        print(fn.__name__)
        fn()
    print(f"\nall {PASS} checks passed")
