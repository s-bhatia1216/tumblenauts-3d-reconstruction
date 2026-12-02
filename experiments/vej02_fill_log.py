"""Fill parabola-log rows 4-15 in rigs/vej02_flight_layout.json.

The flight sheet left rows 4-15 "to be filled from video/audio". The whisper
transcripts hallucinate too much to mine for programs, but the sheet itself
fixes those ("random walk from #3"), and everything else worth logging is in
the reconstruction: which robots were actually airborne and tracked, how much
of the 0g window they cover, their median free-drift speed, and the curated
events verified in the drift / contact / replay analyses.

Handwritten rows 0-3 are left untouched except for added derived fields; every
derived field sits under "derived" with its own source note.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
LAYOUT = REPO / "rigs/vej02_flight_layout.json"

ROUND2_FROM = 11  # tracks: round-1 fleet through p10, round-2 fleet from p11
EVENTS = {  # curated, each verified in the named analysis
    1: "on-floor start - escaped (sheet note)",
    7: "Wakanda hit net-pinned Pembroke at 0.57 m/s; effective restitution "
       "0.17, KE retained 3% (vej02_contact.py)",
    8: "Pembroke and Wakanda seen only by polka fill-in pairs (low trust); "
       "the rod cameras never paired them",
    13: "Mermaid smooth excursion past x=0 (left the tracked arena volume); "
        "Midnight burn signature +0.37 m/s^2 along track (vej02_drag.py)",
    15: "only Mermaid robustly tracked (Frozen traces at low trust); "
        "longest 0g window (36 s)",
}

layout = json.loads(LAYOUT.read_text())
table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
drift = json.loads((REPO / "motion/vej02_drift.json").read_text())
log = layout["parabola_log_partial"]

print(f"{'par':>3} {'round':>5} {'program':24s} {'robots (pts)':42s} notes")
for para in table["parabolas"]:
    n = para["parabola"]
    path = REPO / f"tracks/vej02_tracks/p{n:02d}.csv"
    if not path.exists():
        continue
    by = defaultdict(lambda: [0, 0])
    for r in csv.DictReader(open(path)):
        by[r["robot"]][0 if r.get("tier", "trusted") == "trusted" else 1] += 1
    dur = para["ref_end_s"] - para["ref_start_s"]
    drobots = drift.get(str(n), {}).get("robots", {})
    speeds = [v["median_speed_mps"] for v in drobots.values()]
    derived = {
        "round": 2 if n >= ROUND2_FROM else 1,
        "zero_g_dur_s": round(dur, 1),
        "robots_tracked": {rob: {"trusted": c[0], "low_trust": c[1]}
                           for rob, c in sorted(by.items())},
        "median_drift_speed_mps": round(float(np.median(speeds)), 3) if speeds else None,
        "source": "dense tracks + drift/contact analyses, 2026-11-30",
    }
    if n in EVENTS:
        derived["events"] = EVENTS[n]
    row = log.setdefault(str(n), {})
    if "program" not in row:  # rows 4-15: program fixed by the sheet's sets note
        row["program"] = "random walk"
    row["derived"] = derived
    names = ", ".join(f"{r.split(' ')[0]}:{c['trusted']}+{c['low_trust']}"
                      for r, c in derived["robots_tracked"].items())
    print(f"{n:3d} {derived['round']:5d} {row['program']:24s} {names:42s} "
          f"{derived.get('events', '')[:60]}")

LAYOUT.write_text(json.dumps(layout, indent=1))
print(f"-> {LAYOUT}")
