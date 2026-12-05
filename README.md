# Tumblenauts: vision tracking and collision safety

Code and data for tracking the Tumblenaut robots (Nagpal SSR Lab) with
AprilTags in multi-camera footage, measuring how accurate that tracking is,
simulating the swarm, and testing safety filters that stop robots from
colliding.

The robots carry tag16h5 tags on their sides and a tag25h9 tag underneath.
Everything here runs on a Mac (Apple Silicon) from recorded DJI Osmo Action 6
footage.

## Contents

1. [Setup](#setup)
2. [Repository map](#repository-map)
3. [Data and sessions](#data-and-sessions)
4. [What to run, and what you get](#what-to-run-and-what-you-get)
5. [Key results](#key-results)
6. [Watching long jobs](#watching-long-jobs)
7. [Known limitations](#known-limitations)

## Setup

```bash
brew install git-lfs && git lfs install          # once per machine
git clone git@github.com:s-bhatia1216/tumblenauts-3d-reconstruction.git
cd tumblenauts-3d-reconstruction

conda create -n tumblenauts python=3.11
conda activate tumblenauts
pip install -r requirements.txt
```

Use a native arm64 Python (the conda command above). Intel or beta Python
builds cannot load torch.

Large files (videos, output videos, model weights) are stored with Git LFS.
To clone without them and fetch only what you need:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:s-bhatia1216/tumblenauts-3d-reconstruction.git
git lfs pull --include "output/**"
```

The five-camera sessions (2026-09-29 and 2026-10-15) are too large for the
repository. They are kept next to it on disk:

```
~/Desktop/tumblenauts/new calib videos/synced/       2026-09-29, synced, audio removed
~/Desktop/tumblenauts/10:15 calib runs/by_camera/     2026-10-15, raw, one link per camera
```

The TAP point-tracking experiment also needs the TAPNext++ and BootsTAPIR
checkpoints in `models/tap/` (download links are in `experiments/tap_velocity.py`).

## Repository map

The work has two research branches, and the tree is split along that line:

**Branch 1 — ZeroG 3D reconstruction** (microgravity validation of the robots,
the data analysis behind the next paper after the ants paper). All code in
`reconstruction/`, all data in `rigs/`, `output/`, `tracks/`, `calib/`:

```
reconstruction/
  video_io.py            fast video reading (hardware decode) and H.264 writing
  detect_tags.py         AprilTag detection, one video or a folder
  segment_robots.py      SAM 2 robot outlines from tag detections; --coast-s
                         propagates masks between tag fixes
  sync_cameras.py        audio-based multi-camera sync, trim, audio removal
  detect_synced.py       tag detection at the same instants in every camera
  progress.py            live progress bars for long jobs
  calibrate_cameras.py   lens calibration from a ChArUco board video
  calibrate_from_tags.py lens calibration from the robots' tags (experimental)
  bundle_adjust.py       joint multi-camera calibration (superseded by rig_bundle)
  camera_poses.py        camera world poses from the printed anchor tags
  anchor_bridge.py       bridge anchor tags between cameras (rig_bundle init)
  rig_bundle.py          joint two-half bundle adjustment of the flight rig
                         (lens + tag poses + camera poses)
  multiview_tracks.py    CURRENT reconstruction: all-camera 3D poses per parabola
                         (stereo / tag-PnP / single-ray tiers, 0g smoother, quaternions)
  refine_rig_robots.py   per-parabola floor-camera pose refinement on the robots
  moving_camera_pose.py  per-frame pose of the body cam from the anchor tags
  tracks2d.py            merges SAM 2 masks with human edits for the solver
  propagate_box.py       SAM 2 forward/backward tracking from a human box
  triangulate_robots.py  LEGACY two-tier rod-pair triangulation (superseded by
                         multiview_tracks.py; its tracks/vej02_tracks/ output is
                         kept because the drift/drag/contact scripts read it)
  world_tracks.py        world-frame tracks from tag PnP
  relative_tracks.py     relative 3D tracks (pre-flight sessions)
  error_model.py         measured tracking-error model

webapp/                  local web app: six synced cameras, 3D view, box
                         annotation + SAM 2 propagation, recompute, CSV export
rigs/                    camera layouts; vej02_* = the flown rig (layout, solved
                         lens+poses, parabola windows); p<NN>_rig_solution*.json =
                         per-parabola camera poses; vej02_robot_geometry.json =
                         flight robot tag sizes
calib/                   lens calibration results
tracks/                  track data; vej02_tracks/ = legacy flight tracks (science inputs)
output/                  per-clip detections and masks; p<NN>_multicam/ = the
                         per-parabola product (poses3d.csv is the deliverable);
                         vej02_para/ (tag-only), vej02_dense/ (coast) = legacy windows
experiments/run_parabola.py  one parabola, videos in -> poses3d.csv out (all stages)
experiments/p01_*.py     the stages it runs (work for any parabola number)
experiments/vej02_*.py   the VEJ02 flight processing runbook of the legacy pipeline:
                         transcribe, flight_sync, detect_anchors, detect_robots,
                         segment_robots/segment_dense, tag_vs_mask, drift
robots_zerog.json        flight fleet tag map (robots.json = lab robots)
videos/                  2026-09-21 and 2026-09-23 footage (Git LFS)
models/                  SAM 2.1 weights (Git LFS) and TAP checkpoints (local)
```

**Branch 2 — safety filtering** (collision-safety filters for the swarm,
Fisac-course work and onward):

```
safety/                  safety filters, Monte Carlo evaluation, diagnosis
sim/                     swarm simulator and the 2D / 3D replay tools
realtime/                fast tag tracker and command bridge for live use
motion/                  motion-model fits feeding the simulator (pendulum,
                         blind spots, run/tumble; vej02_drift.json = flight
                         free-drift results, produced by branch 1)
```

`sim/` and `motion/` sit on the boundary: the simulator consumes branch-1
tracks and motion fits, and the filters are evaluated inside it.

## Data and sessions

| Session | Cameras | Format | What is in it |
|---|---|---|---|
| 2026-09-23 | one camera, seven clips | 4K 60 fps, 4K 120 fps, 1080p 30 fps | Single robots on the bench and in the arena (`videos/FILE_MAP.csv` lists them) |
| 2026-09-29 | five, synced | 4K 59.94 fps | All three robots hanging and swinging in the arena, 8.5 min |
| 2026-10-15 | five, synced by audio | 4K 119.88 fps | Same layout as the planned ZeroG flight, robots moved by hand |

Camera names: `black_floor`, `blue_floor`, `pink_floor` (on the floor, looking
up) and `blue_rod`, `pink_rod` (on the curtain rod, 69 in up, looking down).
Positions for 2026-10-15 are in `rigs/2026-10-15_arena.json`, measured from
the arena corner at the Tumblenauts sign.

Robots (`robots.json`):

| Robot | Side tags (tag16h5) | Underside tag (tag25h9) |
|---|---|---|
| Robot A (black/white) | 0, 1, 2 | 3 |
| Robot B (pink/yellow) | 3, 4, 5 | 4 |
| Robot 7 (orange/red) | 6, 7, 8 | 6 |

Measured sizes: side tag 38.4 mm, underside tag 59.2 mm, enclosure 90.2 mm
across and 111 mm tall (all straight across, calipers).

## What to run, and what you get

Each step lists the command and where its output goes. Run from the
repository root with the `tumblenauts` environment active.

### Flight reconstruction, one parabola, all six cameras (current pipeline)

```bash
caffeinate -i python experiments/run_parabola.py --parabola 1 > logs/p01_pipeline.log 2>&1 &
tail -f logs/p01_pipeline.log                      # segmentation is the long stage (~1.5 h)
python webapp/server.py --parabola 1               # http://127.0.0.1:8765
```

Stages, each skipped when its output exists: in-window anchor tags → per-
parabola camera poses (`rigs/p01_rig_solution.json`) → 25 Hz tag detection
on all six cameras → proxy frames → body-cam per-frame pose → SAM 2 masks →
2D tracks (+ human edits) → multi-view solve → floor-camera refinement on the
robots → re-solve → validation. Output in `output/p01_multicam/`:
`poses3d.csv` (per robot per 0.04 s: position, velocity, tier, 95 % error
bound, cameras used, attitude axis and quaternion, raw fix), `trajectories.json`,
`report.json`, `validation.json`. The web app shows the six cameras in sync
with the boxes and the 3D trajectories, lets a human add / relabel / delete
boxes and propagate one with SAM 2, and recomputes the 3D from the browser.
The audit and design live in `docs/multicam_p01_plan.md`.

The numbered steps below are the building blocks (and the legacy
rod-pair pipeline whose `tracks/vej02_tracks/` the science scripts use).

### 1. Detect tags

```bash
python reconstruction/detect_tags.py videos/2026-09-23 --annotate
python reconstruction/detect_tags.py "<video>" --decimate 1 --min-side 20          # arena footage, small tags
python reconstruction/detect_tags.py "<video>" --start-s 347 --end-s 379 --out output/fullrate   # one time window
```

Output in `output/<clip>/`: `detections.csv` (every tag in every frame, with
corners and size), `summary.json` (share of frames with a tag), and with
`--annotate` an `annotated.mp4`. Use `--min-side 80` for close-up footage and
`--min-side 20` for the arena, where tags are 20 to 45 px across.

### 2. Outline robots (SAM 2)

```bash
python reconstruction/segment_robots.py "<video>" --stride 5
```

Output in `output/<clip>/`: `masks/<frame>.png`, `robots.csv` (box, area and
centre per robot) and `segmented.mp4`. About 1.5 s per 4K frame.

### 3. Sync the cameras

```bash
python reconstruction/sync_cameras.py --ref blue_rod --start 70 --out synced --prefix 2026-09-29 \
    black_floor="<file>" blue_floor="<file>" blue_rod="<file>" pink_rod="<file>" pink_floor="<file>"
python reconstruction/sync_cameras.py ... --analyze-only          # offsets only, no re-encode
```

Measures each camera's start offset and clock drift from the audio, then
writes trimmed, re-timed, audio-free videos where frame N is the same instant
in every camera. Output: the synced videos and `sync.json` (offset, drift and
sub-frame phase per camera). Accuracy is about half a frame plus 1 to 2 ms.

### 4. Detect tags at the same instants in every camera

```bash
python reconstruction/detect_synced.py output/2026-10-15_sync/sync.json --every 0.25 --out output/2026-10-15_synced_tags
```

Output: one `detections.csv` per camera with an `instant` column, for
comparing cameras at the same moment.

### 5. Relative 3D tracks and the tracking-error model

```bash
python tracks/relative_tracks.py output/2026-09-29_* --rig rigs/2026-10-15_arena.json \
    --calib calib/osmo_action6_4k60_PROVISIONAL.json --every 10 --out tracks/2026-09-29
python tracks/error_model.py --session 2026-09-29 --trusted blue_floor blue_rod pink_rod \
    --low-trust black_floor pink_floor --focal 1270
```

The safety question depends on distances between robots, and those can be
measured inside each camera's own 3D frame from the tag size, without knowing
where the cameras are. `relative_tracks.py` finds the focal length at which
the cameras agree best on those distances (1,270 px). `error_model.py`
measures the error by comparing cameras that see the same pair at the same
moment, and fixes the failure-set parameters.

Output: `tracks/error_model.json` (error per camera tier, blind spots,
d_min, error bounds), `tracks/2026-09-29_pair_distances.csv` (robot-robot
distance per frame with its error bound) and per-camera 3D positions in
`tracks/2026-09-29/`.

### 6. Motion model

```bash
python motion/fit_pendulum.py output/2026-09-29_<each camera> --rig rigs/2026-10-15_arena.json \
    --out motion/pendulum_fit_2026-09-29.json
python motion/blind_spots.py output/2026-09-29_<each camera> --out motion/blind_spots_2026-09-29.json
python motion/fit_run_tumble.py
```

- `fit_pendulum.py`: swing period and damping per robot.
- `blind_spots.py`: how long each robot goes unseen by every camera.
- `fit_run_tumble.py`: fits run and tumble durations to the Tumblenauts paper
  (Ramshanker et al., ANTS 2026, Fig. 4C).

Output: the JSON files in `motion/`.

### 7. Simulator

```bash
python sim/demo.py --episodes 20 --seconds 120
```

`sim/tumblesim.py` simulates run, tumble and coast with the paper's mass,
thrust and drag, net bounces, the measured camera errors and blind spots
(two camera tiers), optional onboard cameras, and either microgravity or the
suspended arena (measured swing). A `policy(sim, state)` function is where a
safety filter plugs in. `demo.py` runs the no-filter baseline and saves plots
to `sim/out/`.

### 8. Safety filters and evaluation

```bash
python safety/calibrate_nu.py                     # velocity-estimate error bound
python safety/reach_filter.py --build             # Hamilton-Jacobi table (once, a few seconds)
python safety/evaluate.py --episodes 50 --seconds 180
python safety/plot_results.py safety/out/results.json
python safety/diagnose.py --scenario adversarial --filter coast
```

- `common.py`, `base.py`: bounds, velocity estimator, and the shared decision
  loop (operating-limit monitor, certified or best-effort burns, logging).
- `coast_filter.py` (Filter A): each robot's reachable set over 3 s is a moving
  ball, including net bounces.
- `reach_filter.py` (Filter B): Hamilton-Jacobi reachability on (distance,
  closing speed, sideways speed), an exact reduction of the 6D pairwise problem.
- `evaluate.py`: 7 scenarios x 3 filters with paired seeds. Output:
  `safety/out/results.json`, `evaluate.log`, `results.png`.
- `diagnose.py`: traces every entry that followed a certified burn back to
  its cause.

### 9. Replays and videos (matplotlib only)

```bash
python sim/animate.py --scenario adversarial --filter coast --seed 10013      # 2D, sim
python sim/viz3d.py --show                                                    # 3D, sim, interactive
python sim/viz3d.py --save sim/out/replay3d.mp4                               # 3D, sim, video
python sim/real3d.py --show                                                   # real video + 3D
python sim/real3d.py --session 2026-10-15 --camera blue_rod --start-s 348 --fps 30 \
    --detections-dir output/fullrate --save sim/out/real3d.mp4
```

- `animate.py`: top view, no filter next to a filter, same seed.
- `viz3d.py`: the same in 3D (net box, uncertainty spheres, thrust arrows,
  safety-graph edges coloured by worst-case margin).
- `real3d.py`: real footage on the left, where that camera places each robot
  in 3D on the right, with live robot-robot distances.

`--show` opens a window with a time slider and Play/Pause; `--save` writes an
MP4.

### 10. Real-time tracker

```bash
python realtime/fast_tracker.py --video "<file>" --start-s 348 --seconds 30 \
    --compare output/fullrate/2026-10-15_blue_rod/detections.csv --render realtime/out/realtime.mp4
python realtime/fast_tracker.py --camera 0        # live camera, prints robot distances
```

Tracks tags in small full-resolution crops around their predicted position,
and scans the whole frame in four bands spread over four frames to pick up
new robots. Output: `realtime/out/<run>/benchmark.json` (speed, recall and
accuracy against the offline detections), a per-frame log, and with
`--render` an annotated video.

### 11. Other tools

| Script | Status |
|---|---|
| `experiments/tap_velocity.py` | TAPNext++ / BootsTAPIR point tracking and velocity on a 15 s window. Works; results in `output/2026-09-29_blue_rod_tap/`. |
| `calibrate_cameras.py` | Lens calibration from a ChArUco board. Works, but needs the board held close (0.3 to 1 m) to each camera; past captures were too far. |
| `calibrate_from_tags.py` | Single-camera calibration from the robots' tags. Not reliable on its own (tags too small). |
| `bundle_adjust.py` | Joint calibration of all five cameras. Does not converge yet. |

## Key results

| Quantity | Value | Source |
|---|---|---|
| p01 six-camera product: 0g coverage per robot (legacy rod-pair tracks) | Barbie 83 % (9), Wakanda 77 % (0), Dora 74 % (0), Pembroke 69 % (16) | `output/p01_multicam/report.json` |
| p01 floor-camera stereo vs rod-pair truth (median / p95); tag PnP; single ray | 4.2 / 9.6 cm; 9.6 / 27 cm; 17 / 51 cm | `output/p01_multicam/validation.json` |
| Robot-robot distance error, trusted cameras (median / p95 / p99) | 0.9 cm / 13.6 cm / 31 cm | `tracks/error_model.json` |
| Same, low-trust cameras (median / p95) | 11.5 cm / 45 cm | `tracks/error_model.json` |
| Robot seen by any camera | 81 to 88% of the time | `motion/blind_spots_2026-09-29.json` |
| Longest blind spot (any camera) | 1.7 s | same |
| Swing period, Robot A / B / 7 | 2.39 / 2.16 / 1.91 s | `motion/pendulum_fit_*.json` |
| Run / tumble duration (fit to paper) | 15 s / 23 s | `motion/run_tumble_fit.json` |
| Failure distance d_min | 0.110 m | `tracks/error_model.json` |
| Real-time tracker speed (4K 60 / 4K 120 fps footage) | 76 / 69 Hz | `realtime/out/` |
| Real-time tracker distance difference from offline (p95) | 4 to 14 mm | same |

Safety filters, failure-set entries per 3-minute episode (50 episodes each,
`safety/out/results.json`):

| Scenario | No filter | Filter A | Filter B | Filter B, certified burns only |
|---|---|---|---|---|
| nominal | 0.06 | 0.08 | 0.06 | not run |
| aggressive | 0.26 | 0.26 | 0.24 | 0.08 |
| dense (6 robots) | 1.08 | 0.70 | 0.98 | 0.08 |
| adversarial | 6.96 | 1.70 | 3.58 | 1.28 |

Entries after a certified burn: 4 for Filter A and 1 for Filter B inside the
operating limits, out of 1,050 episodes. Each one coincided with camera error
above the 95th-percentile bound. Most remaining entries happen while robots
coast with thrust cut, which no filter can prevent without brakes.

## Watching long jobs

`detect_tags.py`, `segment_robots.py` and `detect_synced.py` write
`progress.json` as they run:

```bash
python reconstruction/progress.py output/2026-09-29_*
```

Other long jobs write progress bars to a log file, for example
`tail -f safety/out/evaluate.log` or `tail -f logs/<job>.log`. Run multi-hour
jobs under `caffeinate -i` with the laptop plugged in, or the Mac will sleep
and pause them.

## Known limitations

- Positions are relative to each camera. The five cameras are not yet placed
  in one arena frame, so keep-out zones in arena coordinates cannot be checked.
- The lens model (f = 1,270 px) was fitted on 4K 60 fps footage. It is used for
  4K 120 fps too, but that is unverified (only 75 comparisons).
- The error bounds are 95th percentiles, so about 5% of fixes exceed them.
  All filter counterexamples trace back to this.
- The arena data contains swinging only, no powered run and tumble. Thrust,
  drag and run/tumble timing come from the paper until the ZeroG flight.
- The real-time tracker was tested on recorded 4K files. A live feed has to be
  4K too; at 1080p the tags are too small to read reliably.
- Robot swing periods are 7 to 10% longer than the measured string lengths
  predict, which suggests the pendulum length was measured from a different
  point.
