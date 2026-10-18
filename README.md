# Tumblenauts: AprilTag robot ID + segmentation

Identify each robot in DJI Osmo Action 6 footage by its AprilTag, then segment
the robot's full silhouette with SAM 2 using the tag as the prompt.

## Getting the repo

Videos, output videos and model weights are stored with [Git LFS](https://git-lfs.com).

```bash
brew install git-lfs && git lfs install      # once per machine
git clone git@github.com:s-bhatia1216/tumblenauts-3d-reconstruction.git
```

To clone only the code and small files, and fetch media later:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone git@github.com:s-bhatia1216/tumblenauts-3d-reconstruction.git
git lfs pull --include "output/**"            # e.g. only the result videos
```

## Repository layout

```
videos/
  FILE_MAP.csv                 new name -> original DJI file name, format, scene, robot
  2026-09-21/                  arena reference photo
  2026-09-23/
    4k_60fps/   4k_120fps/   1080p_30fps/
      2026-09-23_clip03_4k60_bench_robot7.MP4   (+ .LRF low-res proxy from the camera)
output/<clip>/                 results per clip (see below)
models/sam2.1_b.pt             SAM 2.1 base weights
detect_tags.py                 step 1: AprilTag detection
segment_robots.py              step 2: SAM 2 segmentation
video_io.py                    hardware-accelerated reading, H.264 writing
robots.json                    which tags belong to which robot
```

Clip names follow `<date>_clip<NN>_<format>_<scene>_<robot>`. `bench` clips are
close-ups on the lab bench and `arena` clips are in the netted arena.

| Clip | Format | Scene | Robot |
|---|---|---|---|
| clip02 | 1080p 30 fps | arena, through net | none (test shot) |
| clip03 | 4K 60 fps | bench | Robot 7 |
| clip04 | 4K 60 fps | arena | Robot A |
| clip05 | 4K 60 fps | arena | Robot B |
| clip06 | 4K 120 fps | bench | Robot 7 |
| clip07 | 1080p 30 fps | arena | Robot A |
| clip08 | 1080p 30 fps | arena | Robot B |

Clips 07 and 08 were originally in the `4k_120fps` folder, but the files are
1080p at 29.97 fps. Check the camera mode on future 120 fps recordings.

## Setup

```bash
conda create -n tumblenauts python=3.11
conda activate tumblenauts
pip install -r requirements.txt
```

On Apple Silicon use a native arm64 Python (conda above). Intel or beta Python
builds cannot load torch.

## 1. Detect tags

```bash
python detect_tags.py videos/2026-09-23 --annotate      # all clips, with overlay video
python detect_tags.py videos/2026-09-23/4k_60fps/2026-09-23_clip03_4k60_bench_robot7.MP4
```

Writes to `output/<clip>/`:

- `detections.csv`: one row per frame per tag, with frame, time, family, tag ID, robot, center, corners, size, decision margin
- `summary.json`: percentage of frames with a tag read, and count per tag
- `annotated.mp4`: half-resolution video with tag outlines and robot names (with `--annotate`)

The robots carry **tag16h5** tags around the side and a **tag25h9** tag on the
underside. Things to know:

- tag16h5 gives many false positives on background clutter. They are all tiny,
  so `--min-side 80` (pixels per side at 4K, scaled for 1080p) removes them.
  Lower it if the robots are filmed from farther away.
- The script runs one detector per family. A combined detector loses the tag25h9 reads.
- Decoding uses VideoToolbox hardware decode through ffmpeg, about 8x faster
  than OpenCV on the 10-bit HEVC files. Detection runs at about 10–20 fps on 4K.

### Watching long runs

`detect_tags.py` and `segment_robots.py` write `progress.json` as they run. To
watch one or more jobs live, with a progress bar, measured rate and ETA:

```bash
python progress.py output/2026-09-29_*
```

## 2. Segment robots

```bash
python segment_robots.py videos/2026-09-23/4k_60fps/2026-09-23_clip03_4k60_bench_robot7.MP4
python segment_robots.py <clip> --stride 5                 # every 5th tagged frame
python segment_robots.py <clip> --model sam2.1_l.pt        # more accurate, slower
```

Writes to `output/<clip>/`:

- `masks/<frame>.png`: label image where pixel value = robot index in `legend.json` (0 = background)
- `robots.csv`: one row per frame per robot, with the tags seen, bbox, area, centroid and SAM score
- `segmented.mp4`: half-resolution overlay of the segmented frames

Speed is about 1.5 s per 4K frame on an M5 with `sam2.1_b`.

The prompt is a box around the robot, projected from the tag's own coordinate
frame through its homography, plus points on the tag. It follows the robot when
it is tilted or rotated. The region per tag family is set in `PROMPTS` in
`segment_robots.py`.

The committed outputs were produced with `--stride 5`, so segmentation covers
every 5th frame that has a tag. Run without `--stride` for every frame.

## Multi-camera sync

`sync_cameras.py` lines up several cameras that recorded the same session. The
Osmo Actions are not genlocked, so it does the software equivalent:

1. Measures each camera's start offset and clock drift against a reference camera
   by cross-correlating the audio (a robust fit over 10 s windows every 20 s).
2. Re-times every video onto the reference clock and resamples to 59.94 fps with
   nearest-frame selection, so **frame N of every output shows the same instant**.
3. Trims all outputs to the same start and length, strips audio, and re-encodes
   (HEVC 10-bit, VideoToolbox, source bitrate).

```bash
python sync_cameras.py --ref blue_rod --start 70 --out synced --prefix 2026-09-29 \
    black_floor="Black Camera_Floor_....MP4" blue_rod="Blue Camera Shower Curtain Rod.MP4" ...
```

`--start` is seconds on the reference camera's clock (use it to cut camera setup).
`sync.json` records each camera's offset, drift, first source frame and residual
sub-frame phase.

Accuracy: frames align to within half a frame (±8.3 ms) plus a few ms of audio
uncertainty. Sound reaches cameras metres apart at different times depending on
where it comes from. For tighter sync, the cameras need hardware genlock or a
shared visual event such as a flash.

## Lens calibration

`calibrate_cameras.py` computes a camera's lens model (intrinsics) from a video of
the lab's ChArUco board (11x8 squares, DICT_4X4, legacy pattern). It picks
varied views, fits standard and fisheye models, keeps the one with the lower
error on held-out views, and writes `calib/<camera>.json`.

```bash
python calibrate_cameras.py calib_black_floor.MP4 --name black_floor --square-mm 24.0
```

It warns when the board did not reach the edges of the frame or the error is
high. Aim for a held-out error under 0.5 px.

**Capture checklist** (about 1 minute per camera, no arena needed):

1. Use the same camera mode as the session: 4K, 59.94 fps, same FOV and dewarp settings.
2. Tape the board flat to something rigid. Use good light, so there is no motion blur.
3. Keep nothing between the board and the lens (no netting).
4. Hold the board 0.3–1 m from the lens. Tilt it about 45° left, right, up and down.
5. Move it into all four corners and along every edge of the frame.
6. Measure one square with calipers for `--square-mm`.

`calib/osmo_action6_4k60_PROVISIONAL.json` is a stopgap fitted from the few
board views in the 2026-09-29 session. Its error is about 3.4 px, so use it for
development only.

## Relative 3D tracks and tracking-error bound (Week 1)

The failure set depends on distances between robots, and those can be measured
in each camera's own 3D frame (tag size + lens model). No camera positions or
orientations are needed, so no board capture is required.

- `tracks/relative_tracks.py` computes each robot's 3D centre from tag PnP in
  every camera. It sweeps the focal length and keeps the value where cameras
  agree best on robot-robot distances. On 09/29 that is **f ≈ 1,270 px**.
- `tracks/error_model.py` measures the error without ground truth. When two
  cameras see the same pair at the same instant, their distances must agree,
  and the per-camera error is the difference divided by √2. Cameras fall into
  two tiers:

  | Tier | Cameras | Median | 95th pct | 99th pct |
  |---|---|---|---|---|
  | Trusted | blue_floor, blue_rod, pink_rod | 0.9 cm | 13.6 cm | 31 cm |
  | Low-trust | black_floor, pink_floor | 11.5 cm | 45 cm | 73 cm |

  The low-trust cameras see robots near their strongly distorted frame edges.
- Output: `tracks/error_model.json`, and the fused relative track
  `tracks/2026-09-29_pair_distances.csv` (44,512 pair-frames, each with its tier and bound).
- **Failure set:** d_min = 0.110 m (90.2 mm diameter + 2 cm clearance). The
  filters inflate it by e_pair (0.136 m trusted, 0.450 m low-trust) and by the
  growth while a robot is unseen. T_max = 1.70 s (longest blind spot, any camera).
- Limitation: the 10/15 (4K 120 fps) check had only 75 comparisons, so the
  bound for flight-mode footage is provisional.

## Motion model and simulator

These need no camera calibration: swing period, damping and blind-spot
durations are all measured in seconds.

- `motion/fit_pendulum.py` fits a damped swing to each robot's tag track in
  every camera:

  | Robot | Period, 09/29 | Period, 10/15 | Damping ζ |
  |---|---|---|---|
  | A | 2.387 s | 2.386 s | about 0.002 |
  | B | 2.156 s | 2.150 s | about 0.002 |
  | 7 | 1.911 s | 1.913 s | about 0.003 |

  All three swing 7–10% slower than their measured string lengths predict.
  They behave like pendulums 0.17–0.30 m longer than the string. Check for a
  hook or loop that wasn't included in the measurement.
- `motion/blind_spots.py` measures how long each robot goes unseen by all five
  synced cameras (09/29):

  | Robot | Seen | Median gap | 99th percentile | Longest |
  |---|---|---|---|---|
  | A | 81% | 0.03 s | 0.86 s | 1.70 s |
  | B | 85% | 0.07 s | 0.80 s | 1.40 s |
  | 7 | 88% | 0.03 s | 0.68 s | 1.10 s |

- `sim/tumblesim.py` is a run-and-tumble swarm simulator.
  - Two regimes: microgravity (3D, quadratic drag) and arena (the measured
    pendulum swing).
  - Net walls bounce a robot back in an uncertain direction.
  - Close approaches (within d_min) and contacts are recorded once per event.
  - The sensor model samples the measured blind spots and adds Gaussian
    tracking error.
  - A `policy(sim, state)` hook returns `thrust_allowed` and `force_tumble`
    for each robot. That is where a safety filter plugs in.
- `sim/demo.py` runs the no-filter baseline (20 episodes × 120 s, 3 robots):

  | Regime | Episodes with a close approach | Contacts per episode | Peak speed |
  |---|---|---|---|
  | Microgravity | 35% | 0.3 | 0.51 m/s |
  | Arena | 5% | 0.1 | 0.49 m/s |

Parameters marked PLACEHOLDER in `sim/tumblesim.py` are not measured yet:
thrust, mass, drag, run and tumble durations, restitution, tracking error and
hang heights. Replace them with Sneha's numbers or fits from the flight.

### Paper-based actuation (Week 2)

From Ramshanker et al., ANTS 2026:

- **Mass and thrust:** 160 g; thrust 0.060 mN per motor unit, up to 14 mN.
- **Drag:** the paper's 82 cm/s terminal speed at 20% power (3.06 mN) gives a
  quadratic drag of 0.0284 m⁻¹.
- **Run resistance r:** the probability the thruster does **not** fire in a run phase.

`motion/fit_run_tumble.py` fits the step durations the paper does not report
to its Fig. 4C spreads. The result is **tumble 23 s, run phase 15 s**, which
gives 240 / 1048 / 1549 cm vs the paper's 207 / 1012 / 1444 cm.

The simulator adds what the paper's simplified model omits: coasting,
acceleration under thrust, and net bounces. It also uses the measured
two-tier camera errors and blind spots at 59.94 fps, and supports parametric
onboard cameras (assumed: 66° FOV, 1 m range, 5% range error).

## Safety filters (Week 3)

All decisions use camera estimates only; failures are scored on true positions.

- `safety/common.py`: bounds and the velocity estimator (Theil–Sen, 1.5 s).
  `safety/calibrate_nu.py` measures the velocity error bound: **ν = 0.11 m/s**
  (99th pct) away from the net. Near the net a bounce may be in progress, so
  the speed is known but the direction is not.
- `safety/base.py`: the shared loop. It contains:
  - the ODD monitor: a robot unseen longer than T_max cuts thrust on all robots;
  - least-restrictive decisions: allow a burn if certified or no worse than
    coasting, and force an evasive burn along the known heading when coasting
    is already unsafe;
  - a log of every burn as *certified* or *best-effort*, used to attribute
    each failure-set entry.
- **Filter A**, `safety/coast_filter.py`: a coast barrier (CBF-style). Each
  robot's reachable set over a 3 s horizon is a moving ball. Thrust along the
  known heading (±15° cone) shifts it, and a net bounce makes it grow in every
  direction at the bounce speed.
- **Filter B**, `safety/reach_filter.py`: Hamilton–Jacobi reachability. The
  6D pairwise relative state (P, V) reduces **exactly** to (distance, closing
  speed, sideways speed) because the dynamics and the disturbance are
  rotation-invariant. The value table W is solved once by
  `python safety/reach_filter.py --build`, with interpolation error measured
  and subtracted (3.2 cm).
- `safety/evaluate.py`: Monte Carlo over 7 scenarios × 3 filters with paired
  seeds. Results go to `safety/out/results.json`.

### Week 3 results (`safety/out/`, 50 × 3-min episodes per cell, paired seeds)

Entries are failure-set entries per episode, measured on true positions. Each
is traced to its cause: a certified burn, a best-effort burn (no safe action
existed), or coasting only.

| Scenario | No filter | A: coast barrier | B: reachability | B strict (certified only) |
|---|---|---|---|---|
| nominal (3.06 mN, r = 0.5) | 0.06 | 0.08 | 0.06 | – |
| aggressive (14 mN, r = 0.1) | 0.26 | 0.26 | 0.24 | 0.08 (coverage 5.9%) |
| dense (6 robots) | 1.08 | 0.70 | 0.98 | 0.08 (coverage 6.3%) |
| adversarial (tumbles aim at neighbours) | 6.96 | 1.70 | 3.58 | 1.28 |
| onboard cameras (assumed) | 0.26 | 0.20 | 0.14 | – |

Findings:

- **Entries right after a certified burn are rare.** Inside the ODD there
  are 4 (A) and 1 (B) over 1,050 episodes. `safety/diagnose.py` traces every
  one to camera error **exceeding the 95th-percentile perception bound**, not
  to the dynamics model. The guarantee is exactly as strong as the perception
  bound.
- **Coasting collisions dominate what remains.** With no brakes, cutting
  thrust cannot stop two robots that are already on a collision course or
  bounce off the net toward each other. This is the control-authority gap
  (Technical Question 2).
- **The two filters sit at different points on the safety-performance curve.**
  - A refuses 38–85% of thrust requests and cuts adversarial entries by 76%.
  - B refuses about 20% and keeps or raises coverage, but its best-effort
    evasive burns can hurt in crowds.
  - B strict is the safest (dense 1.08 → 0.08), at the cost of most inspection coverage.
- **The ODD monitor works:** with blind spots ×3, it triggers about 22 times
  per 3-minute episode.

## Grouping tags into robots

Each robot carries three tag16h5 tags on its sides and one tag25h9 tag
underneath. `robots.json` maps them, based on which IDs appear together in the
footage:

| Robot | side (tag16h5) | underside (tag25h9) | clips |
|---|---|---|---|
| Robot A | 0, 1, 2 | 3 | 04, 07 |
| Robot B | 3, 4, 5 | 4 | 05, 08 |
| Robot 7 | 6, 7, 8 | 6 | 03, 06 |

Robots A and B are placeholder names. Segmentation drops two kinds of likely
false positives:

- any tag ID not listed in `robots.json`
- any tag read in fewer than `--min-tag-frames` frames of a clip (default 3), which
  catches stray reads of another robot's ID

## 60 vs 120 fps (09/23 footage)

Percentage of frames with at least one confident tag read:

| Clip | Format | Frames with a tag |
|---|---|---|
| clip06 | 4K 120 fps | 66% |
| clip03 | 4K 60 fps | 57% |
| clip04 | 4K 60 fps | 36% |
| clip05 | 4K 60 fps | 17% |
| clip07, clip08 | 1080p 30 fps | 31%, 35% |

The two bench clips of Robot 7 are the closest comparison: 66% at 120 fps against
57% at 60 fps. The clips show different motion, so this is not a controlled comparison. For a
fair test, film the same motion in both modes.

## Known limitations

- A tag seen nearly edge-on around the cylinder shifts the prompt box, so the
  mask covers only part of the robot and can include a hand. Two fixes would
  help: camera calibration with `estimate_tag_pose`, which gives the cylinder's
  true 3D position, or SAM 2's video predictor to carry masks across frames.
- Frames with no readable tag get no mask.
