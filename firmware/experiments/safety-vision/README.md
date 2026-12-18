# Vision safety bench demo

Laptop-side scripts for the bench demo of the vision safety gate, run on
2026-12-15 with Alpine (Z2) and Baja (Z8) hanging on strings in the lab.
One camera watches the two robots; when their measured centre distance
reaches the trigger, the laptop commands both to evade (flywheel slew, then
a fan burn). They exercise the firmware on this branch: `SAFETY`/`SGATE`,
`SAFE ON`, `EVADE`, `EVCFG`.

These files are reference copies. They live in, and run from, the
tumblenauts-3d-reconstruction repository (`realtime/`, branch
`safety-filtering`), because they import its tag tracker
(`realtime/fast_tracker.py`), its command encoder (`realtime/safety_link.py`),
and read its `robots_zerog.json`, `rigs/` and `tracks/error_model.json`.
They will not run from this folder.

| File | What it does |
|---|---|
| `vision_safety_demo.py` | Live loop: camera, AprilTag pose, centre distance, 10 Hz gate word and `EVADE` commands through the dashboard (`POST /api/send`). |
| `annotate_vision_demo_seg.py` | Re-tracks the raw recording and segments each recognised robot (SAM 2.1, seeded from its tags). |
| `annotate_vision_demo.py` | Aligns frames to the logged ticks and renders the captioned, real-time video. |

## Running the demo

1. Flash `base` and `agent` from this branch over USB (there is no OTA). A
   full `esptool read_flash` of each board beforehand lets you put the flight
   firmware back afterwards.
2. Start the ZeroG-Nov dashboard and connect it to the base.
3. From the reconstruction repo:

   ```
   python realtime/vision_safety_demo.py --camera <index> \
       --pair "Alpine (Z2)=2" "Baja (Z8)=8" --show \
       --record out.mp4 --record-raw raw.mp4
   ```

   Add `--dry-run` to see the commands without sending them.

The script disarms both robots, turns `SAFE ON`, and on exit sends
`SAFETY OFF`, `STOP` and `SAFE OFF`. Motor PWM is capped at 200.

## What the 2026-12-15 run showed

- 5 evades in 5 minutes, triggered at 14.4, 10.4, 14.4, 15.0 and 12.1 cm
  (trigger 14.0 cm = 11.0 cm failure distance + 3.0 cm bench margin).
- A robot whose tags are not read has its gate bit dropped and coasts.
- Robot gyro on the last evade: Alpine (free on its string) 106 deg for
  90 deg commanded; Baja (held in the hand) 1.6 deg.

Limits: one hand-held, uncalibrated phone camera, so distances are
approximate and both robots were read about half the time. Strings and hands
resist the turn, and the smallest measured distance was 9.8 cm. This is a
single-threshold bench check of detect, gate and actuate, not the flight
safety filter.
