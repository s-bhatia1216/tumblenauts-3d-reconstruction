# Firmware side of the vision safety gate

These ten files are a copy of the safety-gate work from the Tumblenauts robot
firmware, taken from the `safety-filtering` branch of the lab's firmware
repository (`Princeton-SSR/tumblenauts-firmware`, commit `efb062f`). They are
here so the motor veto can be read next to the laptop code in `realtime/` that
drives it. The firmware repository remains the source; this folder is a
snapshot and is not updated automatically.

| File | What it holds |
|---|---|
| `src/agent.cpp` | Robot firmware: the per-robot motor veto (`SAFE ON`, gate word with a deadman timeout) and the commanded maneuvers `EVADE`, `TURN`, `BURN` |
| `src/base.cpp` | Radio base firmware: relays the laptop's `SAFETY` line to all robots as an `SGATE` broadcast |
| `experiments/ZeroG-Nov/zerognov-agent.cpp`, `zerognov-base.cpp` | The same changes in the flight-campaign copies of the two programs |
| `experiments/ZeroG-Nov/CHECKOUT_COMMANDS.md` | Bench checkout commands for the gate and the maneuvers |
| `experiments/safety-vision/` | Reference copies of the bench demo scripts and their README; the working copies are in `realtime/` |
| `platformio.ini` | Build configuration (pins the ESP32 platform version) |

Not a complete firmware tree: the headers the two programs include
(`now_link.h`, `mac.h`), the libraries, tests and dashboards are in the firmware
repository and are not copied here, so this folder does not build on its own.
The source files are whole files and so also contain the earlier firmware they
extend. Device MAC addresses in `CHECKOUT_COMMANDS.md` are replaced by
`xx:xx:xx:xx:xx:xx`.
