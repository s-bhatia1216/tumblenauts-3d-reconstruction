# Multi-camera reconstruction of one parabola: audit and plan

Written 2026-12-03 in response to Sneha's feedback (TN 12/3/26). Nothing in
this document has been implemented yet; nothing is committed.

## 1. What the feedback asks for

1. Reconstruction must use all cameras, not one. Minimum rule: if at least
   one camera saw a robot's AprilTag, that robot gets a trajectory; SAM 2 (or
   a human box) fills the frames between tag reads.
2. One parabola, every robot in it, every camera: upload the parabola's
   videos, get back a CSV of each robot's pose and its 3D trajectory.
3. A human can inspect and correct the tracking (Roboflow-style web app).
4. Sync the cameras from the audio; use the known camera positions; run
   AprilTag detection on every camera.
5. Interest in the robot that escaped the net (ODD) and in Barbie, the
   passive drifter.

## 2. Audit of the existing pipeline

### 2.1 What already exists and works

| Stage | Where | State |
|---|---|---|
| Audio sync of all 6 cameras (5 rig + body cam) | `experiments/vej02_flight_sync.py` -> `output/flight_sync/sync.json` | Done. Offsets per half, spread <= 5 ms. Body cam included. |
| 0g windows per parabola per camera | `rigs/vej02_parabolas.json` | Done for all 16 parabolas, with a 6th-camera (body_cam) entry. |
| Camera poses for the 5 rig cameras | `reconstruction/rig_bundle.py` -> `rigs/vej02_rig_solution.json` | Done. Joint bundle over both halves, reproj RMS 7.7 px. Rod cameras good; polka cameras weak (see 2.3). |
| Robot tag detection in the 0g windows, 5 cameras | `experiments/vej02_detect_robots.py`, `vej02_detect_polka.py` -> `output/vej02_para/` | Done, but only at 10 Hz (stride 5 of 50 fps). |
| SAM 2 masks with 4 s coast between tag fixes, 5 cameras | `reconstruction/segment_robots.py` (+ SAM 3 drift gate) -> `output/vej02_dense/` | Done at 10 Hz. |
| 3D triangulation | `reconstruction/triangulate_robots.py` -> `tracks/vej02_tracks/pNN.csv` | Done, but rod-pair-centric (see 2.2). |
| Attitude from tag PnP | `sim/flight3d.py` (`orientation_samples`), `experiments/vej02_attitude.py` | Done for the rod cameras only; never written to the track CSV. |
| Replay video (footage + 3D) | `sim/flight3d.py`, `flight3d_batch.py` | Done. One camera's footage at a time on the left; this is what makes the result *look* single-camera. |

### 2.2 Gap 1: the reconstruction is effectively two-camera

`triangulate_robots.py` only calls a point "trusted" when the two rod
cameras (blue_rod x pink_rod) both see the robot at the same instant. The
three polka cameras are used only as "low_trust fill-ins", and only in pairs
that include a rod camera; polka x polka crossings are never used; a single
camera ray is never used. The body cam is not used at all.

Measured on the dense segmentations (fraction of the 0g window, 0.1 s bins):

| Parabola | Robot | seen by >= 1 camera | seen by >= 2 cameras | 3D points produced |
|---|---|---|---|---|
| p01 (32 s) | Barbie (Z6, drifter) | 95 % | 33 % | 28 (2.8 s) |
| p01 | Pembroke (Z3) | 77 % | 48 % | 52 (5.2 s) |
| p01 | Dora (Z5) | 83 % | 52 % | **0** |
| p01 | Wakanda (Z4) | 62 % | 22 % | **0** |
| p00 (21 s) | Wakanda (Z4) | 100 % | 45 % | 20 (2 s) |
| p07 (15 s) | Barbie (Z6) | 100 % | 100 % | 143 (14 s) |

Dora and Wakanda are visible to a camera for most of p01 and get no 3D track
at all. That is the concrete form of "reconstruction appears to be 1 camera
only": the information from 4 of 6 cameras is mostly discarded.

Why the code discards it: (a) trusted tier requires both rod cameras; (b) the
ray-gap gate is 5 cm, which the polka cameras' pose error (2.3) cannot meet;
(c) no single-ray fallback; (d) output grid is 10 Hz and masks coast only
4 s past a tag read, so long tag-less stretches stay empty.

### 2.3 Gap 2: polka (floor) camera poses are weak

`tracks/pair_error_model.json` measured, against the rod-pair truth: rod x
polka pairs 6 to 20 cm median error; polka x polka 16 to 29 cm median; single
polka rays 20 to 34 cm perpendicular error (rod rays: 7.5 cm). The rig solve
itself: polka cameras see only 3 to 4 anchor tags each (all far, upright
tags on the net), one lens model (f, k1, k2) is shared by all five cameras,
and pink_polka was mounted with a non-zero Euler tilt. The pipeline accepted
this and labelled the error rather than reducing it. This is the single
largest lever for a real 6-camera reconstruction: with polka rays at ~5 cm,
the existing triangulator would already produce multi-camera points most of
the time.

Ways to reduce it (in order of expected payoff):
1. Add the robots themselves as calibration targets: at every instant where
   the rod pair gives a trusted 3D point and a polka camera has a tag read or
   mask centroid, that is a 3D-2D correspondence for the polka camera. There
   are hundreds per half. Re-solve polka poses (and optionally a per-camera
   lens) with these added to the anchor-tag residuals.
2. Per-camera lens (the Osmo "Ultrawide" mode may not match the rod cameras'
   lens fit).
3. Use the robots' tag PnP positions (not just mask centroids) from the rod
   cameras as the 3D targets; they carry less bias than mask centroids.

### 2.4 Gap 3: the body cam (6th camera) is unused

It is audio-synced (offset in `sync.json`) and listed per parabola, but has
no anchor detection, no pose, no robot detection. Frame check at p01
(body cam t = 981 s): the mattress anchor tags 0 and 1 and three robots are in
view at close range, so a per-frame PnP pose from the anchors (poses known
from the rig solution) is feasible whenever >= 2 anchors are visible. It is a
moving camera, so its pose must be solved per frame and interpolated or
dropped between anchor sightings. It will be the closest camera to the
robots in many frames (best pixel resolution on tags).

### 2.5 Gap 4: no long-range 2D tracking; detection at 10 Hz only

Tag detection runs at 10 Hz on 50 fps footage (`--stride 5`). SAM 2 coasts at
most 4 s after the last tag read, then the track is dropped. Robots that
drift tag-side-away for longer are lost even though they are visible.
Sneha's rule ("one tag read, then SAM 2 or a human fills the gaps") needs:
tag detection at full or half rate, SAM 2 video propagation forward *and
backward* from every tag read for as long as the mask stays plausible, and a
human override.

### 2.6 Gap 5: identity errors and no correction loop

tag16h5 has 30 codes and a small Hamming distance; round-2 robots (Frozen,
Sunset) appear in round-1 parabolas as 1 % false positives. In p15 blue_polka
flipped Frozen/Sunset labels intermittently (`experiments/vej02_mask_identity.py`
concluded recovery "would need re-segmentation with human-verified
identities"). There is no tool to do that verification.

### 2.7 Gap 6: output is position-only

`tracks/vej02_tracks/pNN.csv` has t, x, y, z, ray gap, n_cams, tier, e95. No
attitude, no per-camera 2D track, no per-frame source (tag / SAM / human).
Attitude exists only inside the replay code.

### 2.8 Gap 7: no web app / annotation tool

Nothing. The closest things are `segmented.mp4` overlays per camera and the
matplotlib replay.

### 2.9 Data reality checks on the request

- **"All 6 robots"**: the flight carried at most 4 robots in the net at a
  time (3 active + 1 drifter). Round 1 (parabolas 0-10): Pembroke Z3,
  Wakanda Z4, Dora Z5, Barbie Z6 (drifter). Round 2 (11-15): Midnight Z1,
  Sunset Z7, Mermaid Z10, Frozen Z9 (drifter). No parabola has 6 robots.
  Most likely "6" means the 6 cameras. To be confirmed.
- **"P0 has a robot escaping the net"**: the flight sheet notes the escape on
  parabola **1** (0-indexed; "on-floor start - escaped"), and the p01 tracks
  show Barbie reaching z = 1.77 m and x = 2.19 m, i.e. above/outside the
  net box; p00 (the motor-sweep test, 21 s) stays within z < 0.6 m. So the
  escape parabola is p01 in our numbering. It also contains Barbie and all
  four round-1 robots, and at 32 s is one of the longest 0g windows.
  **Recommendation: p01.** Best-coverage alternative for a clean demo: p07.

## 3. Plan: full 6-camera reconstruction of p01

Target output, per parabola:

```
output/p01_multicam/
  cams/<camera>/tracks2d.csv     frame, t_ref, robot, x0,y0,x1,y1, cx,cy, source(tag|sam|human), conf, tag_ids
  cams/body_cam/pose.csv         frame, t_ref, R, t, n_anchor_tags, reproj_px  (per-frame camera pose)
  poses3d.csv                    t_ref, robot, x,y,z, qw,qx,qy,qz (or axis), n_cams, cams, tier, e95_m, source
  trajectories.json              per robot polyline + attitude samples, for the viewer
  annotations.jsonl              every human edit (append-only, replayable)
  report.json                    coverage before/after, residuals, leave-one-camera-out
```

### Stage A: multi-view triangulation that uses every camera (1-2 days)

Replace the rod-pair hierarchy in `triangulate_robots.py` with one general
solver, keeping the old behaviour reachable for comparison:

- N-view weighted least squares on rays, with RANSAC over camera subsets so
  one bad ray does not poison the point; per-camera weights from
  `pair_error_model.json` (mono ray error).
- Single-ray fallback in 0g: robots coast with near-zero acceleration, so a
  constant-velocity smoother (RTS / Kalman, process noise from
  `motion/vej02_drift.json`) turns one camera's ray into a position
  constraint. Tier it `single_ray` with its own error bound.
- Tag PnP from *any* camera (not only rod cams) as a position + attitude
  measurement; attitude written to the CSV.
- Output at the detection rate (25 or 50 Hz), not 10 Hz.

Deliverable: `poses3d.csv` for p01 from the data already on disk; the
coverage table in 2.2 recomputed. This alone should give Dora and Wakanda
tracks.

### Stage B: dense per-camera 2D tracks for all cameras (2-3 days, ~3-5 h GPU)

- Tag detection at 25 Hz (stride 2) on all 6 cameras over p01's window
  (ref 937.7-969.7 s, +-5 s): `detect_tags.py` as today, body cam added.
- SAM 2 **video** propagation (ultralytics `SAM2VideoPredictor` or the Meta
  `sam2` video API) seeded from every tag read, run forward and backward,
  kept while the mask passes the existing plausibility/SAM 3 gate. Replaces
  the 4 s coast limit. Store masks at reduced resolution or as RLE to keep
  disk manageable.
- Identity: a tag read overrides SAM identity; between reads, identity
  comes from the propagation chain; conflicts (two chains claim one blob,
  or a blob with no chain) are written to a `needs_review` list for the
  web app.
- Robot-visible-but-untracked detection: SAM 3 concept query ("small
  cylindrical robot") at 1 Hz over the window to find blobs no chain
  covers; these also go to `needs_review`.

### Stage C: body cam as the 6th camera (1-2 days)

- tag36h11 detection on the body-cam window at 25 Hz.
- Per-frame PnP against the anchor poses in `vej02_rig_solution.json`
  (>= 2 tags; 1 tag only with the previous frame as prior). Lens: start with
  the shared rig lens, check reprojection; fit its own lens if residuals
  are high.
- Pose smoothing with a short window; frames with no pose are excluded from
  triangulation (ray not formed), never interpolated over long gaps.
- Then run Stage B's detection/SAM on it and feed Stage A.

### Stage D: polka camera pose refinement (2 days)

- Build the robot-based 3D-2D correspondences from Stage A's trusted points
  and the polka cameras' tag reads (2.3, option 1), across both halves.
- Re-run the bundle with these residuals added (and per-camera lens as an
  option); accept if polka rod-x-polka pair error drops from ~10 cm to
  <= 5 cm median on held-out instants. Re-run Stage A.

### Stage E: web app for inspection and correction (3-5 days)

Local app (FastAPI backend reading/writing the CSV/JSONL above; browser
front-end with six synced video panes, a shared scrubber on the reference
clock, 2D overlays of boxes/masks/IDs, and a three.js 3D panel with the
trajectories and camera frusta). Human actions:

- draw / move a box on any camera frame and assign a robot (-> `human` row
  in `tracks2d.csv`, appended to `annotations.jsonl`);
- relabel or delete a track segment;
- "propagate from here": re-run SAM 2 from the human box;
- mark "not a robot";
- "recompute 3D" for the parabola; download `poses3d.csv`.

Why local rather than Roboflow: the inputs are 15-17 GB 4K files, the
correction has to feed back into *this* pipeline's CSVs, and the 3D view
and the camera sync are specific to the rig. Roboflow/CVAT remain options
for pure 2D box labelling export/import if a bigger labelling effort is
wanted later; the `tracks2d.csv` format should be convertible to/from CVAT
video XML so that door stays open.

### Stage F: validation and write-up (1 day)

- Coverage table (2.2) before/after, per robot, per tier.
- Leave-one-camera-out: triangulate without camera X and measure the
  reprojection of the result into X.
- Tag-vs-mask check (`experiments/vej02_tag_vs_mask.py`) extended to all
  cameras.
- The escape event in p01: Barbie's trajectory through/over the net with
  per-point error bounds; Barbie's free drift as the passive reference.

### Suggested order and effort

A (quick win on existing data) -> B -> C -> E (so correction can start while
D is being worked) -> D -> F. Roughly two weeks of work for one person; GPU
time dominated by Stage B (SAM 2 at ~1.5 s per 4K frame single-image mode;
video mode is faster per frame).

## 4. Locked decisions this plan touches (from .claude/skills/do-not-sabotage)

The repo's decision log records, from 2026-12-01/02, that the `trusted` tier
is rod-pair-only and byte-identical to the rod-only tracks, that polka rays
are never blended into trusted points, that polka x polka pairs are never
used, and that the rig is not patched without a validated better pose. This
plan does not overwrite any of that:

- `tracks/vej02_tracks/` and its `trusted` tier stay untouched; the science
  scripts keep consuming them. The 6-camera product is a *separate* output
  (`output/p01_multicam/`) with its own, newly measured tiers.
- Stage A uses every camera, including polka x polka and single rays, but
  only inside the new product, and every point carries its own measured
  error class. Whether those tiers are good enough for science is a Stage F
  result, not an assumption.
- Stage D is the "better pose" the decision log asks for before any rig
  patch: it is accepted only if validated on held-out instants, and the
  current `vej02_rig_solution.json` is kept as the fallback.

Sneha's request ("use all cameras") and the logged decision ("n_cams=2
dominance is the hierarchy working") pull in different directions; the
resolution proposed here is the two-product split above. This needs explicit
approval before implementation starts.

## 5. Progress log

### 2026-12-03 (same day as the plan; user approved p01, 6 cameras, the
two-product split, local web app, 25 Hz, body cam publishable)

Built, on branch `multicam-p01`, nothing committed:

| Piece | File | State |
|---|---|---|
| Slice check | — | p01 windows inside every file with margin; audio re-sync inside the window: residuals 0.1–4 ms |
| Stage A solver | `reconstruction/multiview_tracks.py` | Done. Tiers stereo_rod / stereo_mixed / stereo_polka / pnp / single_ray / interp; RTS 0g smoother with innovation gate; relative mask-size cap (3× the robot's median tag mask) kills drifted masks; moving-camera hook; fleet-round roster; selftest. Reproduces the 62 legacy trusted points exactly when run with the shipped rig (1.4 cm median with the 25 Hz masks); with the per-parabola rig they move 4.7 cm median / 22 cm p95 — that is the rig drift, see below. |
| Flight tag sizes | `rigs/vej02_robot_geometry.json` | FITTED from rod truth: tag16h5 22.9 mm, tag25h9 45.0 mm (lab robots: 38.4 / 59.2). **Needs caliper confirmation.** PnP vs rod truth after the fit: 15 cm median / 27 cm p95 (all cameras pooled). |
| 25 Hz detection, 6 cameras | `experiments/p01_detect_all.py` → `output/p01_multicam/det/`, `anchors/` | Done (37 min). |
| Body-cam pose | `reconstruction/moving_camera_pose.py` → `cams/body_cam/pose.csv` | Done: 235 poses over 938–957 s (static mattress tags preferred, see Stage C note). |
| Dense SAM 2, 6 cameras | `experiments/p01_segment_all.py` → `seg/` | Done (85 min, six cameras; coast 10 s, 2-frame grid, SAM 3 gate). 2D rows per camera: black_polka 1,976, blue_polka 1,555, body_cam 1,289, pink_polka 918, pink_rod 581, blue_rod 421. |
| Proxy frames | `experiments/p01_extract_frames.py` → `frames/<cam>/*.jpg` | Done, 6 × 1,050 frames (3 min). |
| Web app | `webapp/server.py`, `webapp/static/index.html` | Working (`python webapp/server.py --parabola 1` → http://127.0.0.1:8765). Six synced panes, scrubber, coverage strip, three.js 3D with frusta/trails/halos, add/relabel/delete boxes, "propagate last box" (SAM 2 fwd/back), recompute, CSV export, needs-review list. Checked headless: no console errors. |
| Human edits → solver | `reconstruction/tracks2d.py`, `reconstruction/propagate_box.py` | Round-trip tested. Propagation of a real seed: 5 s track, 7.7 px median agreement with the old SAM track; ~1.5 s/frame on MPS. |
| Validation | `experiments/p01_validate.py` → `validation.json` | Done on the 25 Hz product (see "25 Hz six-camera product" below). Takes `--rig`; must be the product's rig. |
| Pipeline runner | `experiments/run_parabola.py` | Done; refuses to start under an interpreter missing the deps (the system `python3` has a broken scipy — use the `tumblenauts` env). |

Stage A on the EXISTING 10 Hz data, p01 0g coverage (old → new):
Barbie 9 % → 80 %, Pembroke 16 % → 53 %, Dora 0 → 49 %, Wakanda 0 → 53 %.
Validation (10 Hz data): without the rod cameras, stereo_polka lands 16 cm
median from the rod truth (100 % within its own e95), single_ray 16 cm, pnp
11 cm; leave-one-camera-out perpendicular residuals: rod cams 6 cm median,
polka cams 10–13 cm. Those are the honest numbers for the floor cameras
until Stage D refines their poses.

**Finding (2026-12-03, afternoon): the rig is not static.** Detecting the
anchor tags *inside* the p01 window and comparing with the rig-time medians
(first 10 min of each file): the rod cameras' tags are shifted 17–32 px
uniformly (the cameras drift ~1° over a half), and the net-mounted tags
(4–9) move with the net by up to 90 px between parabolas; only the mattress
tags (0, 1, 2) are quasi-static. Consequence: camera poses must be solved
per parabola from in-window anchors. Done for p01: `experiments/p01_detect_anchors.py`
+ `rig_bundle.py` → `rigs/p01_rig_solution.json` (2.7–4.7 px residuals vs
4–7 px for the half-level rig). Stage D on top of that
(`reconstruction/refine_rig_robots.py`, robots as targets, time-split
hold-out) → `rigs/p01_rig_solution_refined.json`: floor-camera held-out ray
error pink_polka 15 → 5.8 cm, black_polka 23.5 → 4.6 cm, blue_polka
12 → 10.8 cm median. Per-camera lens fitting was tried and rejected (no
held-out gain, unidentifiable). With the refined rig, PnP vs rod truth
improves to 10 cm median / 21 cm p95. The pipeline runner
`experiments/run_parabola.py --parabola N` chains all stages (anchors →
rig → detect → frames → bodycam → segment → tracks2d → solve → refine →
resolve → validate) with skip-if-done.

**Body cam (Stage C, done for p01):** 25 Hz anchor detection sees tags in
561 of 1,050 window frames. Solving against all tags rejected most frames
(the net tags flap in 0g, so their rig positions are wrong at any given
instant: 47 px residuals on net-only combinations, 0.9 px on mattress tag
1 alone; a per-camera lens does not help). `moving_camera_pose.py` now
prefers the static mattress tags (0, 1, 2) and gates net-only solves at
30 px: 235 poses (109 from static tags at 5.9 px median, 126 with net tags
at 4.8 px) covering 938–957 s of the window; the camera is blind (operator
prone) after +27 s anyway.

**25 Hz six-camera product (2026-12-03, evening)** —
`output/p01_multicam/poses3d.csv`, 2,983 rows, grid 0.04 s, all six cameras,
rig `rigs/p01_rig_solution_refined.json`. Produced by
`run_parabola.py --parabola 1 --stages tracks2d solve refine resolve validate`
(0.3 min after segmentation).

0g coverage: Barbie 83 %, Wakanda 77 %, Dora 74 %, Pembroke 69 % (legacy
tracks: 9 / 0 / 0 / 16 %). Rows by tier: stereo_rod 203, stereo_mixed 145,
stereo_polka 1,268, pnp 766, single_ray 502, interp 99. Attitude fixes
512–976 per robot.

Stage D on 25 Hz (time-split hold-out, p01 only): pink_polka ray error
14.3 → 3.3 cm median, black_polka 20.4 → 4.7 cm, blue_polka 11.9 → 9.6 cm.
Caveat: the fit moves the floor cameras 25–44 cm and 6–10° from their
in-window anchor solve and their anchor residuals rise to 10–17 px — the
floor cameras' anchors are the net tags, which move, so the robots are the
better reference, but the camera "positions" in the refined rig are
effective, not physical.

Validation, same rig as the product (`validation.json`): without the rod
pair, stereo_polka lands **4.2 cm median / 9.6 cm p95** from the rod truth
(n = 92, 100 % within its e95), pnp 9.6 / 26.9 cm (100 % within), single_ray
16.6 / 50.9 cm. Leave-one-camera-out perpendicular residuals, median:
pink_rod 5.2 cm, blue_rod 7.7, black_polka 7.9, blue_polka 8.1, pink_polka
11.6, body_cam 12.2. PnP vs rod truth over the whole product: 9.7 cm median
/ 22 cm p95 (n = 480).

Two corrections made while checking these numbers:
1. `p01_validate.py` had been solving its sub-runs with the shipped rig
   while the product used the refined one, so the first 25 Hz validation
   reported stereo_polka at 15.8 cm. It now takes `--rig` and the runner
   passes the product's rig.
2. The single-ray tier's e95 came from the smoother's posterior, which is
   far too confident along the ray (only 4–9 % of single-ray points fell
   within their own bound). Inflating the measurement noise for temporal
   correlation (`--corr-s`, `--corr-points`) was tried: it widens the bounds
   to at best 60 % calibration and makes the positions worse (26 cm median),
   so it is off by default. Instead single-ray rows report
   `e95 = max(posterior, 0.5 m)` (`SINGLE_RAY_E95`, the measured p95);
   93 % of them are now within their bound. Read single-ray rows as "which
   ray, roughly where along it".

Legacy cross-check: with the per-parabola rig, the 62 legacy trusted points
are reproduced to 4.7 cm median / 22 cm p95 / 29 cm max (57 matched at the
same tick; 5 fall between 0.04 s ticks). With the shipped rig and the same
25 Hz masks they match to 1.4 cm median, so the difference is the rig drift
measured above, not the segmentation. Implication for the locked tracks:
p01's trusted tier carries a rig-drift bias of that size (its 1.4 cm ray gap
measures consistency, not accuracy). Not changed — recorded for the user.

Web app re-checked on the 25 Hz product (headless, 1600×1000): six panes,
2,983 poses in the 3D view, frusta now drawn from the same rig as the points,
no console errors, no failed requests. Export route no longer races a
recompute (reads the bytes first).

**2026-12-04 — jitter + app legibility (user feedback).** The trajectories
looked jittery. Measured: implied |acceleration| from consecutive 25 Hz rows
had a 90th percentile of 45–106 m/s² (0g drift is ~0.1), with 1–3 cm jumps
per tick inside the stereo tiers and 7 cm jumps at tier changes. Cause: the
stereo tiers wrote the raw triangulated point while the other tiers wrote
the smoothed one — raw noise, not the rate. Now every row carries the
smoothed position and the raw fix moves to `raw_x_m/raw_y_m/raw_z_m` (the
legacy cross-check uses the raw columns, so it is unchanged). After:
p90 |a| 0.18–0.37 m/s², tier-change steps < 1 cm; validation numbers
unchanged. Web app: camera panes 2 columns by default (581 px wide at
1600 px, menu for 1/2/3, double-click a camera name to enlarge it), outlined
high-contrast boxes with labelled pills and saturated robot colours, the
coverage strip labelled (robot names, tier legend with plain-language
meaning and error, seconds-into-0g axis, current-time cursor), a
"How to annotate" panel, and 3D paths that no longer join a robot across
gaps. Rod cameras carry few boxes while the robots sit on the mattress
(20–30 px, below the tag-read threshold) — that is the case for human boxes
+ propagate.

Open: SAM 2 backward propagation exists only in the human-seeded path (the
dense pass coasts forward only); interp-tier e95 is model-based and
unvalidated (no truth exists at interpolated ticks by construction); the
flight tag sizes (22.9 / 45.0 mm) still need caliper confirmation; a human
look at the trajectories in the app before anything is committed.

### 2026-12-05 — flight tag sizes checked against the measured lab sizes

The user's caliper numbers (38.4 / 59.2 mm) are for the lab robots A/B/7.
Tested whether they also describe the flight fleet (Z1–Z10):

| Test | Result |
|---|---|
| PnP on the 182 mm anchors vs the p01 rig, five static cameras | range ratio 0.99–1.05 median, bearing < 1.2° — lens and stereo scale are right |
| Robot PnP with 38.4 / 59.2 mm vs rod-stereo truth, p01, all cameras and robots | 1.65× too far (tag16h5, n = 282), 1.33× (tag25h9, n = 163); same on every camera, robot and pixel size |
| 2026-11-10 lab floor run, same flight robots, PnP vs mattress plane | 1.7× (Midnight), the same bias on the ground |
| Frame crops | bottom tag's black square about half the 90 mm enclosure width (~45 mm); side tags much smaller than the lab print |

Conclusion: the flight robots carry smaller prints than the lab robots, so the
fitted 22.9 / 45.0 mm stay in `rigs/vej02_robot_geometry.json`. One caliper
reading on a flight robot (black border edge) would replace the fit.
Side note from the crops: tag16h5 hamming-0 false positives exist (a shirt
logo, a sign); the PnP margin gate removes them.

Also today: `VEJ02_parabola_clips/` (per-camera lossless cuts of every 0g
window, 95 clips, 19 GB) handed to Sneha; p07 pipeline started
(`logs/p07_pipeline.log`) as the collision case — closest observed approach
in the audit, 8.9 cm Pembroke–Wakanda at t_ref 261 s.

### 2026-12-05 (evening) — p07, the collision parabola, through the same pipeline

`run_parabola.py --parabola 7` end to end (detect 21 min, segment 82 min).
One fix on the way: a per-parabola rig from a second-half parabola was
written under `half1`, so the solver failed with `KeyError: 'half2'`;
`rig_bundle.py --half-names` now labels the half from the parabola.

Product `output/p07_multicam/poses3d.csv`: 1,905 rows at 25 Hz, round-1
roster (Pembroke, Wakanda, Dora, Barbie — the legacy tracks never had Dora
in p07). 0g coverage Pembroke 100 %, Barbie 100 %, Wakanda 56 %, Dora 51 %.
Validation vs rod truth: stereo_polka 7.5 cm median / 51 cm p95 (n = 607,
99 % within e95) — worse than p01 because pink_polka sees only two anchor
tags in this window (its refine moved it 97 cm / 24°; black_polka 30 cm /
7.5°). Treat the p07 floor-camera poses as effective, not physical.

Closest approach: Pembroke–Wakanda 1.7 cm centre separation at t_ref
262.32 s (+3.5 s into 0g), 18 ticks (0.7 s) under the 11 cm contact
distance; legacy stereo had 8.9 cm at +2.3 s. The flight log already names
this event (Wakanda hit net-pinned Pembroke at 0.57 m/s). Caveat: at that
instant Wakanda's rod-camera boxes are coasting masks (no tag read), so the
fix is stereo_mixed with a 31 cm e95; the contact geometry wants a human box
on Wakanda in the app around +2 to +4 s (`webapp/server.py --parabola 7
--port 8766`).

Safety replay on the six-camera product (`safety/replay_flight.py --source
multicam`, 25 Hz fixes held per 0.1 s control period, tiers mapped
stereo_rod/mixed → trusted, polka/pnp/single_ray → low_trust, interp
dropped; `safety/out_flight_replay/replay_{coast,reach}_multicam.json`):

| p07 | robots | ODD exit (unseen > 1.7 s) | burns denied | coast barrier h < 0 |
|---|---|---|---|---|
| legacy tracks | 3 | 76 % of periods | all | 5.4 s |
| six-camera | 4 | 44 % | all | 14.3 s |
| p01 six-camera | 4 | 26 % | all | 28.9 s |

Reading: the reconstruction halves the time the filter is blind (the ODD
exit was mostly a sensing artefact), but with four robots in a 2 m net the
coast barrier is negative essentially whenever robots are near each other,
so Filter A (and the HJ filter) would simply deny every burn. A coast-only
backup cannot stop a 0.57 m/s approach that is already under way; this is
the real-data case for the evade filter (commanded tumble + burn), which
is the next safety experiment to run on these tracks.

### 2026-12-05 (night) — Filter E (commanded evade) on the real p07 contact

`safety/replay_evade.py --parabola 7` (→ `safety/out_flight_replay/evade_p07.json`).
Two parts. (1) In the loop on the six-camera fixes: Filter E commands
Wakanda to evade at t_ref 259.2 s, 3.1 s before the recorded 1.7 cm minimum
at 262.32 s; the pair's coast barrier had been negative since the window
began (8.5 s before). (2) Counterfactual by superposition: the evader follows
its recorded track plus the displacement its burn would add (coast 1.0 s
while slewing, burn at the robot's measured thrust — Wakanda 8.83 mN,
Pembroke 9.81 mN, 160 g — within a 30° cone, then coast); the others follow
their recorded tracks; swept command lead and burn length; a cell is "clear"
when 95 % of cone headings keep the pair outside d_min = 11.0 cm.

Why superposition: Wakanda's recorded speed rises 0.22 → 0.66 m/s in 1.2 s
while dropping 0.6 m (residual g during the pushover), then it bounces off
the mattress beside the net-pinned Pembroke and leaves upward at 0.64 m/s.
That is 5–7× the thrust acceleration (0.055 m/s²), so a ballistic rollout
from the state at the command time is meaningless; the recorded track is
the only honest "everything else".

Lead time at which the evade clears the contact (burn length in s):

| evader | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| Wakanda (moving, 0.2–0.6 m/s) | never (≤ 8 s) | never | 8 s | 8 s | 8 s |
| Pembroke (net-pinned, < 0.05 m/s) | 8 s | 5 s | 4 s | 4 s | 4 s |

(8 s lead = 254.3 s, during the pull-up before 0g began.) With the lead the
filter actually gave (3.1 s), Pembroke with a 2 s burn reaches 0.13 m on the
exact heading and 83 % of cone headings clear; Wakanda cannot clear at any
burn length.

What this says for the safety branch: (a) the default 0.5 s burn is too
short — at 9 mN a 0.5 s burn is 0.03 m/s of delta-v; 2 s burns are needed
for the evade to mean anything; (b) the recovery step picks the endangered
robot with the worst own margin, which here is the fast-moving one that
cannot be helped; it should pick the robot whose maneuver gains the most
separation (the pinned, slow one), i.e. evaluate the counterfactual gain,
not the margin; (c) lead time is the binding constraint: the pair was
endangered from the start of the window but the first command came only
when Wakanda's fix became trusted-tier, so the filter must be allowed to
command evades on low-trust fixes. Caveats: superposition ignores how a
displaced Wakanda would bounce differently; the Pembroke track after the
impact includes the hit (small, it was pinned); heading error uniform in
the cone; evade parameters (1.0 s slew, 30°) are still the uncalibrated
assumptions from firmware week.

### 2026-12-06/07 — Filter E v2 from the p07 lesson, every filter re-run on the real tracks and in simulation

Commits `9d050b81` (filter) and the results commit that follows. Three
changes to `safety/evade_filter.py`, each traceable to the 2026-12-05 night
entry, plus one the changes exposed:

1. **Longer burn, at the robot's own thrust.** Default 0.5 → **1.0 s** (not
   the 2 s the p07 table suggested; see the ablation below), filter default
   and `Config.evade_burn_s`. The evade's displacement uses the robot's
   measured thrust (`rigs/zerog_fleet.json`, 0 for a drifter) as a lower
   bound; the fleet maximum still bounds the adversarial growth terms.
2. **Evader by counterfactual gain.** The recovery step scores every
   (endangered robot, action) by the rise in that robot's worst *future*
   margin — the part of the horizon the action can influence, t ≥ 0.1 s for
   a burn, t ≥ 1.0 s for an evade — takes the largest first, then re-scores
   with it fixed. Filter P keeps its rule (most-endangered robot first, each
   taking its own best action), so the E–P difference is attributable.
3. **Future window, not full-horizon minimum.** This is what the "low-trust
   gate" turned out to be: the full-horizon minimum is pinned at t = 0 when
   the present uncertainty (a low-trust fix is a 22 cm ball) already puts
   the pair inside d_min, and no action changes t = 0, so the old rule never
   commanded anything until the fix became trusted. There was no explicit
   tier gate to remove.
4. **Lockout.** A commanded maneuver is not re-issued while its slew + burn
   is under way (the simulator restarts the slew on a new command, which
   would have cancelled every burn longer than the 1 s re-decision).

The evade ball is the robot's coast ball — wall logic included — plus the
burn displacement on the centre and displacement × sin 30° on the radius:
the same superposition as the flight counterfactual.

**p07 in the loop, v2.** `safety/replay_evade.py --parabola 7`: the first
command is now **Pembroke at t_ref 253.8 s**, the first control period in
which the pair's coast barrier is negative, **8.5 s** before the recorded
1.7 cm minimum (v1: Wakanda at 259.2 s, 3.1 s before). Superposition
counterfactual for the maneuver as commanded (Pembroke, 1.0 s burn at
9.81 mN, from the 255.8 s re-command, the earliest with a full track):
coast-only 0.017 m → exact heading **0.296 m, 100 % of cone headings clear
d_min**; with a 2.0 s burn 0.360–0.395 m. The one Wakanda command (258.4 s)
clears on 25 % of headings; the gain rule prefers Pembroke whenever both
are candidates and only falls to Wakanda while Pembroke is locked out.

**Every filter on the p07 six-camera tracks** (`replay_flight.py --source
multicam`, 255 control periods, ODD exit 44 % for all):

| filter | thrust denied per period | h_min | commands |
|---|---|---|---|
| A coast, A strict, B reach, B strict, F strict, P | 100 % | −2.30 m (B: −1.27 m) | none |
| F fleet (best effort) | 58 % | −2.30 m | grants the arg-max-margin joint action when nothing is certified |
| E v2 | 100 % of requests | −2.30 m | 16 evades in 25 s; for the pair before contact: Pembroke 253.8, 255.8, 258.4, 261.0 s, Wakanda 258.4 s |

Filter P issues no recovery burn on the real tracks because vision gives no
heading (its burn ball grows isotropically and never improves a margin);
the evade's commanded heading is what makes recovery possible without
heading telemetry. On p01 (six cameras, 39 s) E v2 is in ODD exit 26 % of
the time and issues 13 evades.

**Simulation, all nine filters on the flight-grounded simulator**
(`safety/sweep.py --out safety/out_v2`, 8 scenarios × 9 filters × 50 × 180 s,
paired seeds 10000–10049, 57 min on 9 cores; `safety/out_v2/results.json`,
`frontier.png`, `safety/compare_results.py` for the full table against the
midterm). The Dec 2 re-run on the measured contact model covered only
none/A/B/F; P, E and the strict variants ran on it here for the first time.
Every filter except E reproduces its midterm numbers within paired-seed
noise. E v2 (1.0 s burn):

| scenario | E v1 (midterm) entries | E v2 entries | P entries | A entries | E v2 contacts (fast) | E v2 thrust refused | E v2 coverage (P) |
|---|---|---|---|---|---|---|---|
| nominal | 0.04 | **0.00** | 0.08 | 0.08 | 0.00 (0.00) | 11 % | 8.8 % (8.6 %) |
| aggressive | – | **0.00** | 0.22 | 0.20 | 0.00 (0.00) | 12 % | 15.4 % (12.8 %) |
| dense | 0.30 | **0.04** | 0.52 | 0.74 | 0.04 (0.04) | 35 % | 26.6 % (20.6 %) |
| adversarial | 1.30 | **0.40** | 1.78 | 1.60 | 0.24 (0.18) | 46 % | 19.8 % (14.0 %) |
| onboard | – | **0.00** | 0.12 | 0.20 | 0.00 (0.00) | 12 % | 15.5 % (13.0 %) |
| out_of_odd | – | **0.00** | 0.14 | 0.12 | 0.00 (0.00) | 26 % | 10.5 % (15.0 %) |
| arena | – | **0.68** | 0.30 | 0.26 | 1.74 (0.38) | 54 % | 0.8 % (0.7 %) |
| flight | 0.00 | **0.00** | 0.00 | 0.00 | 0.00 (0.00) | 36 % | 2.3 % (1.8 %) |

Paired Wilcoxon on proximity entries, E v2 against P: dense p = 0.001
(0.04 vs 0.52), adversarial p < 0.001 (0.40 vs 1.78), nominal p = 0.046
(0.00 vs 0.08). Against F strict, the safest midterm filter: dense p = 0.26
(0.04 vs 0.10, at 35 % thrust refused instead of 99 %), adversarial
p < 0.001 (0.40 vs 1.38). E v2 has the highest coverage of any filter in
dense (26.6 %, no filter 25.6 %). (E v1 column from `safety/out_midterm/results.json`, which holds E for four
scenarios only.) **Arena is the exception**: E v2 has 0.68 entries and
1.74 contacts per episode against P's 0.30 / 0.56, but only 1 of 50 seed
pairs differs (p = 0.32), i.e. one episode in which commanded evades under
the unmodeled pendulum fed a string of contacts. The arena regime is outside
the ODD (midterm Table I) and the pendulum must be modeled before any evade
is commanded there. Caveat: 50 episodes; E v2's remaining
entries in adversarial include 5 after a certified burn (to be checked
against the error bound as in the midterm).

**Burn-length ablation** (same E v2 selection, `--evade-burn`;
`safety/out_v2/ablation_burn{0.5,1.0,2.0}_*`):

| scenario | 0.5 s burn | 1.0 s burn (default) | 2.0 s burn |
|---|---|---|---|
| nominal | 0.08 entries, 0.00 fast, 41 % refused | 0.00 entries, 0.00 fast, 11 % refused | 0.02 entries, 0.00 fast, 11 % refused |
| aggressive | 0.00 entries, 0.00 fast, 11 % refused | 0.00 entries, 0.00 fast, 12 % refused | 0.10 entries, 0.02 fast, 19 % refused |
| dense | 0.10 entries, 0.02 fast, 30 % refused | 0.04 entries, 0.04 fast, 35 % refused | 0.24 entries, 0.08 fast, 42 % refused |
| adversarial | 1.04 entries, 0.54 fast, 47 % refused | 0.40 entries, 0.18 fast, 46 % refused | 0.58 entries, 0.48 fast, 46 % refused |
| onboard | – | 0.00 entries, 0.00 fast, 12 % refused | 0.08 entries, 0.04 fast, 19 % refused |
| out_of_odd | – | 0.00 entries, 0.00 fast, 26 % refused | 0.00 entries, 0.00 fast, 28 % refused |
| arena | – | 0.68 entries, 0.38 fast, 54 % refused | 0.34 entries, 0.22 fast, 43 % refused |
| flight | 0.00 entries, 0.00 fast, 39 % refused | 0.00 entries, 0.00 fast, 36 % refused | 0.00 entries, 0.00 fast, 33 % refused |

So the p07 lesson "burn ≥ 2 s" was half right: 0.5 s is too short
everywhere, but 2 s makes the evader fast enough to raise contact speeds
and entries with third robots in the 6-robot scenario, and the real p07
contact clears with 1 s because v2 commands 8.5 s early. The 2 s row is
kept as `ablation_burn2.0_*`. Videos: `safety/out_v2/videos/` (P vs E v2 on
the midterm's adversarial seed 10000; the dense seed 10001 forced-collision
window, where P takes 2 entries and E v2 none — rendered with the 2 s burn).

**For firmware testing (2026-12-07).** The live loop
(`realtime/live_loop.py`) runs the coast barrier and only gates thrust
(`SAFETY <mask>`); an evade needs a second protocol word carrying a robot id
and a heading, and the A2 slew calibration (1.0 s, 30°) that firmware week
was meant to produce. Parameters the filter now assumes: slew 1.0 s, cone
30°, burn 1.0 s at each robot's measured thrust, lockout 2.0 s per command
(slew + burn).

### 2026-12-07 — the p01 escape as an ODD event: a workspace monitor

What happened (six-camera track, box frame, `output/p01_multicam/poses3d.csv`):
Barbie (Z6, the passive drifter) rises from z = 0.17 m at 950 s to 1.6 m at
954 s, reverses, and accelerates diagonally toward the far corner, reaching
**0.87 m/s** at 956.3 s — above the ODD speed bound v_max + ν = 0.81 m/s and
far above anything a thruster can do (sim max 0.66 m/s): residual g during
the pushover, not a push by a robot (nearest robot 0.43 m). It crosses the
y = 2.0 m net plane at **956.95 s** at 0.78 m/s, reaches 1.38 m outside, and
re-enters at 959.6 s. Dora and Pembroke press the same wall at 957.8–959.6 s
to 0.15–0.17 m — that is net stretch, not escape. No filter can prevent this
(a drifter takes no commands and the net is the designed boundary), so the
question is detection: the midterm's ODD table lists the workspace as a
fixed condition with no online monitor.

Workspace monitor (`safety/base.py`, `Bounds.workspace_margin_m`,
`workspace_persist_fixes`): a robot's fix outside the arena box by more
than the margin, for N consecutive fixes, is an ODD exit (all coast, cause
logged); the count resets on a fix inside. Choosing the parameters from the
flight: net stretch on every track is ≤ 0.17 m, so margin 0.25 m; the real
escape is 22 consecutive trusted fixes outside at > 0.25 m over 2.2 s, while
every other excursion in the flight (legacy rod-pair tracks: p03 Pembroke
0.89 m, p04 Barbie 1.33 m, p11 Mermaid 3.61 m, …) is a run of ≤ 4 fixes,
mostly low-trust stereo outliers, so N = 5.

Replay (`replay_flight.py --workspace-margin 0.25`, outputs `*_ws0.25.json`):

| | trip | relative to the net crossing |
|---|---|---|
| speed monitor (already in the ODD) | 956.8 s | −0.15 s (the filter's own velocity estimate lags the smoother by ~0.8 s) |
| workspace monitor, margin 0.25 m, N = 5 | 958.0 s | +1.0 s (+0.6 s is the margin, +0.4 s the persistence) |
| false trips: p07 six-camera, all 14 legacy parabolas | none | |

So on p01 the ODD was exited by speed 0.15 s before the crossing and would
have been held by the workspace monitor through the excursion (all robots
coast until a fix inside resets the count at 959.6 s; the next exit is a
blind spot at 963.7 s). ODD exit on p01 rises from 25.7 % to 34.2 % of
periods. The escape also shows why the near-net branch matters: Barbie
re-enters at 0.55 m/s with a direction no fix could predict, which is
exactly the "speed known, direction unknown" model. For the final report's
ODD table: Workspace → online monitor "fix > 0.25 m outside the box for 5
consecutive fixes", response "all coast, exit logged". Caveat: the monitor
only exists where the six-camera product exists; on the legacy tracks the
same escape is a single fix and would not trip it.

### 2026-12-07 — every parabola in the web app; six-camera batch over the flight

`webapp/server.py` now serves every parabola from one process: a **parabola
dropdown** in the header (or `?p=N`) switches; every API route takes `p`,
frames are served from `/output/pNN_multicam/frames/`, jobs are keyed per
parabola, and `/api/parabolas` reports each parabola's state (6-cam product,
pipeline stage if running, legacy only). Start as before:
`python webapp/server.py --parabola 1 --port 8765`.

The six-camera pipeline is running over the 14 parabolas that only had the
legacy product (`experiments/run_all_parabolas.py`, started 2026-12-07
05:44, sequential, order p00, p02–p06, p08–p15; ~2 h per parabola from p07's
timings scaled by window length, so ~35–40 h). Progress:
`python experiments/run_all_parabolas.py --progress` or
`tail -f logs/batch_parabolas.log`; the dropdown shows "running: <stage>"
until a parabola's `poses3d.csv` lands, then "6-cam".

## 6. Decisions needed before implementation (answered 2026-12-03)

1. Parabola: **p01** (escape + Barbie + all four round-1 robots), or p07 for
   the cleanest coverage?
2. "6 robots" = 6 cameras, 4 robots? (No parabola has more than 4.)
3. Web app: local FastAPI + browser app (recommended), or CVAT/Roboflow for
   2D labelling with our own 3D viewer?
4. Output rate: 25 Hz (stride 2) recommended; 50 Hz doubles GPU time.
5. Whether the body cam's operator-held footage is wanted in the published
   reconstruction (it contains crew faces).

### 2026-12-07 — flight-robot calipers: both tag sizes confirmed

The user calipered the flight robots, black border edge to black border edge:
side tags 25.8 mm, belly tag 42.8 mm (a first message said 35.8 for the side
tag; that was a typo, corrected the same afternoon).
Checked against the footage two ways, neither using calipers:

1. `experiments/tag_size_check.py`: IPPE range with the lab print sizes over
   the six-camera stereo range (rod + mixed tiers), every finished parabola
   (p00–p04, p07), bearing-gated at 5°. The anchors pin the lens and stereo
   scale to 1–5 %, so lab size / ratio is the physical black-square size.
2. Close crops of the largest detections (body cam on Pembroke, pink_polka on
   Wakanda, blue_polka on Dora and Barbie): the belly black square is about
   half the 90 mm end disc; the side black square is about a quarter of the
   body width, with a white sticker margin of only ~10 % per side.

| robot | tag25h9 implied (n) | tag16h5 implied (n) | per side-tag id |
|---|---|---|---|
| Barbie (Z6) | 44.7 mm [43.2–45.8] (1044) | 25.3 mm [22.1–26.3] (1062) | 15: 21.3, 16: 30.2, 17: 25.4 |
| Dora (Z5) | 43.8 mm [40.4–46.4] (336) | 23.5 mm [21.9–26.8] (158) | 12: 23.2, 13: 23.2, 14: 24.2 |
| Pembroke (Z3) | 45.0 mm [43.6–45.9] (555) | 24.9 mm [22.9–26.4] (1876) | 6: 23.9, 7: 25.4, 8: 25.6 |
| Wakanda (Z4) | 42.6 mm [40.9–44.7] (97) | 23.3 mm [21.2–24.2] (140) | 9: 24.3, 10: 23.8, 11: 21.7 |
| all | 44.7 mm [43.0–45.9] (2032) | 25.1 mm [22.4–26.3] (3236) | |

Brackets are the ratio's interquartile range. Both caliper readings sit inside
the data's spread on every robot. `rigs/vej02_robot_geometry.json` is now
**tag16h5 25.8 mm, tag25h9 42.8 mm (calipers)**, replacing the 2026-12-03 fit
of 22.9 / 45.0 mm. Solve → refine → resolve → validate re-run on p00–p04 and
p07 with the new sizes (`logs/resolve_tagsize_v3.log`, under a minute each;
coverage unchanged, pnp-tier fixes move a few cm, stereo tiers under 1 cm);
p05 onward in the batch pick the file up at their solve stage. Side note: the
three largest "tag16h5" detections in p01/p07 at hamming 0 and decision
margin > 30 are the cargo net, so false positives survive the margin gate
and only the PnP/association gates remove them.

Third check, no PnP at all: longest black-square edge in pixels over the
robot's SAM silhouette short side (all four corners inside the mask, mask
area ≥ 2.5 × edge²; p01 + p07). The metric runs high (the belly median
already exceeds its face-on maximum, so masks sit inside the true outline),
but the side/belly ratio on the same camera cancels that: body cam 0.33/0.52,
pink_polka 0.30/0.64, pink_rod 0.29/0.64 at the 95th percentile, i.e. the side
black square is 0.46–0.63 of the belly one — 20–27 mm for a 42.8 mm belly
tag, which brackets the 25.8 mm calipers.

### 2026-12-08 — the batch finished: six-camera products for all 16 parabolas

`experiments/run_all_parabolas.py` ended at 06:09 after 24.4 h (14 parabolas,
62 to 186 min each; p04 and p05 took 3 h because the sound-branch sweep
shared the machine). Every parabola now has `output/pNN_multicam/poses3d.csv`
(1,905 to 3,297 rows at 25 Hz), `report.json`, `validation.json`, and shows as
"6-cam" in the web app dropdown. One-table summary:
`python experiments/multicam_summary.py` → `output/multicam_summary.json`
(coverage per robot, floor-stereo error vs the rod-pair truth, leave-one-
camera-out, peak stereo speed per robot); the table itself is in
`docs/docs.md` §1.4 (local). Headlines: coverage per robot 38 to 100 %
(median 79 %; round 2 lower, the robots sit nearer the walls); floor-stereo
median 3 to 24 cm per parabola (p01 3.8, p03 3.2, p06 4.0, p08 4.2 cm; p04
21.4 and p14 24.0 cm are the weak ones; p13 has no polka-vs-rod overlap at
all); peak stereo speeds active median 0.51 m/s, drifter median 0.50 m/s, the
p01 escape (0.87 m/s) still the fastest drifter. pnp-tier rows gave 2 to
3 m/s single-tag outliers on p10 and p13 and are excluded from the speed
table. To eyeball in the app: p00 (Pembroke 42 %), p13 (Sunset 1.53 m/s on
stereo_polka at 1592 s), p10 (Barbie / Pembroke 3.4 cm apart at 822 s, a
near-contact not in the flight log), p04 / p14 (floor-stereo accuracy).

Safety side, same day: every filter replayed on all 16 products
(`safety/out_1d_replay/run_replays_full.sh`, under two minutes): ODD exit
36.5 % of control periods over the flight, coast-only filters deny 99.8 to
100 % inside the ODD on every parabola, 197 E v2 commands, 13 monitor trips
(p01's two on trusted fixes; the other 11 on low-trust fixes, review list in
`docs/docs.md` §6 item 16).
