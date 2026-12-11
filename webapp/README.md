# Multi-camera 3D inspection web app

A local web app for looking at a multi-camera 3D reconstruction next to the
footage it came from, and for correcting the 2D tracking that feeds it. It
was built for the Tumblenauts ZeroG flight (six cameras, up to four robots,
one parabola at a time), but the server is a thin file reader and the page is
a single HTML file, so it can be pointed at other data with modest changes.
This document describes what it does, every file it reads and writes, its
HTTP API, and how to adapt it to another project.

![the app on parabola 1](docs/screenshot.png)

## Contents

1. [What you see](#what-you-see)
2. [Running it](#running-it)
3. [Architecture](#architecture)
4. [Time model](#time-model)
5. [Data contract: files the server reads](#data-contract-files-the-server-reads)
6. [Files the server writes](#files-the-server-writes)
7. [HTTP API](#http-api)
8. [Client constants](#client-constants)
9. [Adapting it to another project](#adapting-it-to-another-project)
10. [Limitations](#limitations)

## What you see

- **Camera grid** (left): one pane per camera, all showing the same instant
  on the reference clock. Boxes are the 2D tracks (solid = SAM 2 mask started
  from a tag read, dashed = coasting mask with no recent tag read, dotted =
  human-drawn or propagated from a human box); dots are AprilTag detections.
  Double-click a pane title to enlarge it; the "columns" selector changes the
  grid. The grid is sized so that every camera fits between the header and the
  timeline without scrolling the page; the side column scrolls on its own.
- **3D view** (right, top): the arena box, every fixed camera as a frustum
  (blue = top cameras, grey = floor cameras, red = the moving body cam at its
  per-frame pose), each robot as a cylinder at true size, a translucent halo
  of radius e95 (the 95 % error bound of that fix), a 3 s trail and the faint
  full path. Drag to orbit, wheel to zoom.
- **Annotate** (right): View / Add box / Relabel / Delete modes, the robot
  selector, "apply ±N s" to repeat an edit over neighbouring frames,
  "Propagate last box" (SAM 2 follows a human box forward and backward),
  "Recompute 3D" (re-runs the solver with the edits) and the CSV download.
- **Needs review**: time ranges where a robot is seen by at least one camera
  but has no 3D point; click a line to jump there.
- **Timeline** (bottom): one coverage bar per robot across the window,
  coloured by the tier that produced each 3D point; shaded band = the 0g
  window; red line = current time; scrubber below. Keys: ← → step one tick
  (0.04 s), space = play/pause.

## Running it

```bash
conda activate tumblenauts                 # fastapi, uvicorn, numpy; SAM 2 via ultralytics for propagation
python webapp/server.py --parabola 1 --port 8765
# open http://127.0.0.1:8765        ?p=N or the dropdown switches parabola
```

Requirements: a product folder for the parabola (see the data contract), the
proxy frames for the cameras you want to see, and, for the two job buttons,
the pipeline scripts in `reconstruction/` plus the raw video (propagation
decodes the original file; its root comes from `TN_FLIGHT_FOOTAGE`).
The server binds to 127.0.0.1 only. three.js is loaded from jsDelivr, so the
first page load needs internet access (see Limitations to vendor it).

## Architecture

```
webapp/server.py          FastAPI, ~370 lines. Reads CSV/JSON from the product folder,
                          serves /output/** and /static/** as files, appends
                          annotations, launches two pipeline jobs in threads.
webapp/static/index.html  the whole client, ~530 lines: vanilla JS + three.js
                          (ES module from a CDN). No build step.
```

Flow: the page calls `/api/meta` once (window, cameras, robots, colours, rig),
then `/api/tracks2d/<cam>` per camera, `/api/poses3d`, `/api/bodycam_pose`,
`/api/prop/<cam>`, and polls `/api/jobs` every 3 s. Frames are plain JPEGs
fetched from `/output/p<NN>_multicam/frames/<cam>/<k>.jpg` and cached in the
browser (600 images). Every API route takes `?p=N`; the server caches one
context per parabola, so one process serves the whole flight.

## Time model

Everything is placed on one **reference clock**, `t_ref`, the clock of the
reference camera (`blue_rod`). Each camera has an offset from the audio sync:
`t_ref = t_cam + offset`. The 3D product is on a fixed grid of
**0.04 s ticks** (25 Hz); the client indexes 2D rows by `round(t_ref × 25)`.
Source video frames are at **50 fps**, so the source frame index of camera
`c` at time `t_ref` is `round((t_ref − offset_c) × 50)`; proxy frames are at
25 Hz and the k-th proxy (1-based) is at `t_cam = t_cam_start_s + (k−1)/25`.
The 50 fps, 25 Hz and 4K→960 px scale are constants in the client (see
[Client constants](#client-constants)).

## Data contract: files the server reads

Paths are relative to the repository root (`ROOT` in `server.py`). "pNN" is the
zero-padded parabola number.

### Configuration (project-wide, read on every context load)

| File | Used for | Shape |
|---|---|---|
| `rigs/vej02_parabolas.json` | the list of episodes and their per-camera windows | `{"parabolas": [{"parabola": 1, "half": "half1", "ref_start_s", "ref_end_s", "dur_s", "cameras": {"<cam>": {"file": "<video file name>", "start_s", "end_s"}}}]}` (start/end in that camera's own clock) |
| `output/flight_sync/sync.json` | camera offsets to the reference clock | `{"halves": {"<half>": {"offsets_s": {"<cam>": {"offset": float, ...}}}}}` |
| `rigs/pNN_rig_solution_refined.json`, else `rigs/pNN_rig_solution.json`, else `rigs/vej02_rig_solution.json` | camera frusta in the 3D view, lens and anchor tags passed to the client | `{"lens": {"f", "k1", "k2"}, "tags": {"<id>": {"R", "centre_w"}}, "halves": {"<half>": {"cameras": {"<cam>": {"R": 3×3 world→camera, "t": [3], "position_w": [3]}}}}}` |
| `rigs/vej02_flight_layout.json` + `rigs/zerog_fleet.json` | which robots are in this episode (the roster) and their display names | layout: `fleet_rounds.round_<r>.{active: ["Z3 Pembroke", ...], drifter: "Z6 Barbie"}` and `parabola_log_partial["<N>"].derived.round`; fleet: `{"robots": [{"id": "Z3", "name": "Pembroke", ...}]}`. Robot display name = `"<name> (<id>)"`, which is also the key in every CSV |

### Product folder `output/pNN_multicam/` (per episode)

| Path | Required | Format |
|---|---|---|
| `frames/<cam>/00001.jpg …` | for the pane to show footage | 960×540 JPEG proxies at 25 Hz, 1-based, covering [window start − 5 s, window end + 5 s] |
| `frames/<cam>/meta.json` | with the frames | `{"camera", "file", "proxy_fps": 25, "source_fps": 50, "width": 960, "height": 540, "scale": 4.0, "t_cam_start_s", "n_frames", "offset_to_ref_s"}` |
| `tracks2d/pNN_<cam>/<video stem>/robots.csv` (else `seg/…/robots.csv`, else legacy `output/vej02_dense/pNN_<cam>/<stem>/robots.csv`) | yes, per camera | columns `frame,time_s,robot,tags,x0,y0,x1,y1,area_px,cx,cy,sam_score,source`; pixels in 4K; `time_s` in the camera clock; `source` ∈ tag, coast, human, prop |
| `det/pNN_<cam>/<video stem>/detections.csv` (else legacy `output/vej02_para/…`) | optional (tag dots) | columns `frame,time_s,family,tag_id,name,cx,cy,side_px,corners,decision_margin,hamming`; rows with an empty `name` are unassigned tags and are skipped |
| `poses3d.csv` | yes for the 3D view, the coverage bars and the export | columns `parabola,t_ref_s,robot,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,tier,e95_m,n_cams,cams,ray_gap_m,raw_x_m,raw_y_m,raw_z_m,ax,ay,az,att_age_s,qw,qx,qy,qz,att_src`; the client uses `t_ref_s, robot, x/y/z_m, tier, e95_m, cams, ax/ay/az` |
| `report.json` | optional | passed through to the client untouched (`S.report`) |
| `cams/body_cam/pose.csv` | optional (moving-camera frustum) | columns `frame,t_cam_s,t_ref_s,n_tags,tags,reproj_px,r1…r9,t1,t2,t3,cam_x,cam_y,cam_z`; `r1…r9` row-major world→camera |
| `prop/<cam>/<id>.csv` | optional | robots.csv schema, written by propagation jobs |
| `annotations.jsonl` | optional | see below; created on first edit |

The 3D frame is the one of the rig solution: tag 0 at the origin, metres,
z up. The arena box drawn in the 3D view (2.15 × 2.0 × 2.2 m, placed at
+x, −y) is hard-coded in the client.

## Files the server writes

- `output/pNN_multicam/annotations.jsonl`: append-only, one JSON object per
  line, each with `ts` (epoch seconds) and `id` (ms timestamp string):
  - `{"action": "add", "cam", "frame", "t_ref", "robot", "box": [x0,y0,x1,y1], "span_s"}`
    (box in 4K pixels, `frame` is the source frame index)
  - `{"action": "relabel", "cam", "frame", "t_ref", "from_robot", "robot", "span_s"}`
  - `{"action": "delete" | "not_robot", "cam", "frame", "t_ref", "robot", "span_s"}`
  - `{"action": "propagate", "cam", "frame", "robot", "box", "forward_s", "backward_s"}`
    (a record of the job; its rows land in `prop/<cam>/<id>.csv`)
  Undo = `DELETE /api/annotations/<id>` or remove the line by hand. The page
  applies edits visually at once; they reach the 3D product only after
  "Recompute 3D", which runs `reconstruction/tracks2d.py` (merges them into
  `tracks2d/`) and then `reconstruction/multiview_tracks.py`.
- `output/pNN_multicam/job_<name>.log`: stdout and stderr of each job.
- `output/pNN_multicam/prop/<cam>/<id>.csv|json`: propagation results.
- `output/pNN_multicam/poses3d.csv`, `trajectories.json`, `report.json`:
  rewritten by the recompute job.

## HTTP API

All routes accept `?p=N` (parabola). Without it the `--parabola` given at
start is used.

| Method, path | Returns |
|---|---|
| `GET /` | the page |
| `GET /api/parabolas` | every episode with its state: `poses3d` (product exists), `frames`, `legacy_tracks`, `stage` (from `logs/pNN_pipeline.log` if a pipeline is running) |
| `GET /api/meta` | `parabola, half, ref_start_s, ref_end_s, pad_s, robots[], colors{}, cameras{cam: meta.json}, static_cams{cam: {position, R, t}}, windows{}, offsets{}, lens, anchor_tags` |
| `GET /api/tracks2d/{cam}` | `rows[]` (`frame, t_ref, robot, box, c, source, tags`), `tags[]` (`frame, t_ref, robot, key, c, side`), `annotations[]` for that camera, and the source file paths |
| `GET /api/poses3d` | `rows[]` (`t, robot, p[3], tier, e95, cams, axis[3] or null`) and `report` |
| `GET /api/bodycam_pose` | `rows[]` (`t, pos[3], R[9], n_tags, reproj`) |
| `GET /api/prop/{cam}` | propagated `rows[]` in the tracks2d row shape |
| `GET /api/annotations` | the annotation list |
| `POST /api/annotations` | body `{cam, frame, action, robot?, box?, from_robot?, span_s?, t_ref?}` → the stored record |
| `DELETE /api/annotations/{id}` | removes one record |
| `POST /api/jobs/recompute` | starts tracks2d + multiview_tracks for this parabola (one at a time per parabola) |
| `POST /api/jobs/propagate` | body `{cam, frame, robot, box, forward_s?, backward_s?}` → starts `propagate_box.py` on the raw video |
| `GET /api/jobs` | `{name: {status, started, ended?, log, cmd, tail}}` for this parabola |
| `GET /api/export/poses3d.csv` | the current product as a download |
| `GET /output/**`, `GET /static/**` | static files |

## Client constants

Things in `static/index.html` that encode this project and are the first to
change for another one:

| Constant | Where | Meaning |
|---|---|---|
| `CAM_ORDER` | top of the script | pane order; must match `CAMS` in `server.py` |
| `TIER_STYLE` | top of the script | the solver's tier names → opacity, colour, legend text |
| `960 / 3840` (`sc`) and `× 50` (`srcFrame`) | `render`, `canvasXY`, `onUp`, `srcFrame` | proxy scale relative to the source frame, and source fps |
| `Math.round(t * 25)`, `0.04` | `indexTracks`, `render`, key handler | the 25 Hz product grid |
| `BoxGeometry(2.15, 2.0, 2.2)` and its translate | `init3d` | the arena box |
| `CylinderGeometry(0.0451·1.8, …, 0.111·1.8)` | `init3d` | the robot drawn at 1.8× true size (45.1 mm radius, 111 mm tall) |
| `c.includes('rod')` | `init3d` | which cameras get the blue frustum |
| `camera.position / controls.target` | `init3d` | initial 3D viewpoint |

And in `server.py`: `CAMS`, `COLORS` (robot display name → hex), the
`folder` map in `/api/jobs/propagate` (camera → footage subfolder), the file
search order in `window_file`, and the job commands in `recompute` and
`propagate`.

## Adapting it to another project

The server knows nothing about parabolas beyond the words: an "episode" is a
time window with one video file per camera. To reuse the app on another
dataset:

1. **Write the episode table** in the shape of `rigs/vej02_parabolas.json`
   (one entry per episode, per-camera file and window) and a sync file with
   per-camera offsets to your reference camera. If all cameras are
   genlocked, every offset is 0.
2. **Provide a rig solution** with each fixed camera's world→camera `R`, `t`
   and `position_w`, so the 3D view can draw frusta in the same frame as the
   3D points. (`reconstruction/rig_bundle.py` solves one from printed
   AprilTag anchors; any calibration that yields `R, t` per camera works.)
3. **Name the robots** and give the roster per episode. The simplest change
   is to replace the `fleet_rounds` lookup in `load_context` with a fixed
   list or a field of your episode table, and to put colours in `COLORS`.
4. **Extract proxy frames** at 25 Hz, 960×540, with a `meta.json` per camera
   (`experiments/p01_extract_frames.py` does this with ffmpeg; the only
   parameters are the window, the scale and the fps).
5. **Produce the 2D tracks** in the robots.csv schema (any detector or
   segmenter; boxes in source pixels, times in the camera clock, `source`
   tag or coast) and, if you have them, tag detections in the detections.csv
   schema. Only `frame, time_s, robot, x0..y1, cx, cy, source` are read.
6. **Produce the 3D product** `poses3d.csv` with at least
   `t_ref_s, robot, x_m, y_m, z_m, tier, e95_m, cams` (`ax, ay, az` may be
   empty). Define your tier names in `TIER_STYLE`.
7. **Wire the two jobs** or disable them. `recompute` should turn
   `annotations.jsonl` + your 2D tracks into new tracks and a new
   `poses3d.csv`; `propagate` needs the raw video and SAM 2 (ultralytics).
   To ship a read-only viewer, hide the Annotate box and the two routes.
8. **Adjust the client constants** above: source fps and proxy scale, grid
   step, arena box, robot size, camera order and frustum colour rule.

A minimal read-only deployment therefore needs: episode table, sync file,
rig solution, roster, proxy frames + meta, robots.csv per camera, and
poses3d.csv.

## Limitations

- Single user, no authentication, localhost only. Annotations are appended
  without locking: do not run two servers on the same product folder.
- The whole 2D track table of each camera is sent to the browser on load
  (fine for a 40 s window at 25 Hz; a long recording would want paging).
- Proxy frames are 25 Hz, so odd 50 fps source frames are not shown; boxes
  drawn on them are still stored at the exact source frame index.
- three.js comes from a CDN. For offline use, download
  `three.module.js` and `examples/jsm/controls/OrbitControls.js` (0.160.0)
  into `webapp/static/vendor/` and point the import map at them.
- The jobs run the project's own scripts with the server's interpreter; they
  are not sandboxed and inherit the server's working directory (the repo root).
