# Tumblenauts: AprilTag robot ID + segmentation

Identify each robot in DJI Osmo Action footage by its AprilTag, then segment the
robot's full silhouette with SAM 2 using the tag as the prompt.

## Setup

```bash
conda create -n tumblenauts python=3.11
conda activate tumblenauts
pip install -r requirements.txt
```

Use a native arm64 Python (conda above). The `/usr/local/bin/python3.11` on this
Mac is an Intel build and `/usr/local/bin/python3.12` is a beta, and torch fails
to load on both. The first segmentation run downloads SAM 2 weights into `models/`
(or into the working directory if `models/` is absent).

## 1. Detect tags

```bash
python detect_tags.py "TN Videos 09:23" --annotate      # all videos, with overlay
python detect_tags.py path/to/video.MP4                 # one video
```

Writes `output/<video>/detections.csv` (frame, family, tag id, center, corners,
size, decision margin), `summary.json` and optionally `annotated.mp4`. When given
several videos it prints a comparison of the percentage of frames with a tag read.

The robots carry **tag16h5** tags around the side and a **tag25h9** tag on the
underside. Things to know:

- tag16h5 gives many false positives on background clutter. They are all tiny,
  so `--min-side 80` (pixels per side at 4K, scaled for 1080p) removes them.
  Lower it if the robots are filmed from farther away.
- The script runs one detector per family. A combined detector loses the tag25h9 reads.
- Decoding uses VideoToolbox hardware decode through ffmpeg, about 8x faster
  than OpenCV on the 10-bit HEVC files. Detection runs at about 20 fps on 4K.

## 2. Segment robots

```bash
python segment_robots.py path/to/video.MP4               # every frame with a tag
python segment_robots.py path/to/video.MP4 --stride 5    # quicker preview
python segment_robots.py path/to/video.MP4 --model sam2.1_l.pt   # more accurate
```

Writes `output/<video>/masks/<frame>.png` (label image: pixel value = robot index
in `legend.json`), `robots.csv` (per robot per frame: bbox, area, centroid) and
`segmented.mp4`. Speed is about 1.5 s per 4K frame on an M5 with `sam2.1_b`.

The prompt is a box around the robot, projected from the tag's own coordinate
frame through its homography, plus points on the tag. It follows the robot when
it is tilted or rotated. The region per tag family is set in `PROMPTS` in
`segment_robots.py`.

## Grouping tags into robots

Each robot carries three tag16h5 tags on its sides and one tag25h9 tag
underneath. `robots.json` maps them, based on which IDs appear together in the
09/23 videos:

| Robot | side (tag16h5) | underside (tag25h9) | videos |
|---|---|---|---|
| Robot A | 0, 1, 2 | 3 | 0004, 0007 |
| Robot B | 3, 4, 5 | 4 | 0005, 0008 |
| Robot 7 | 6, 7, 8 | 6 | 0003, 0006 |

Rename them as needed. Once `robots.json` exists, segmentation ignores any
tag ID not listed in it, which filters out the remaining one-off false positives.

## 60 vs 120 fps (09/23 footage)

Percentage of frames with at least one confident tag read:

| Video | Mode | Frames with a tag |
|---|---|---|
| 0006 | 4K 120 fps | 63% |
| 0003 | 4K 60 fps | 55% |
| 0004 | 4K 60 fps | 36% |
| 0005 | 4K 60 fps | 17% |
| 0007, 0008 | 1080p 30 fps* | 31%, 35% |

\*0007 and 0008 are in the `4k_120fps` folder but are 1080p at 29.97 fps (as is
0002 in `4k_60fps`). Check the camera settings for those clips.

The clips show different motion, so this is not a controlled comparison. For a
fair test, film the same motion in both modes.

## Known limitations

- A tag seen nearly edge-on around the cylinder shifts the prompt box. Two
  fixes would help: camera calibration with `estimate_tag_pose`, which gives the
  cylinder's true 3D position, or SAM 2's video predictor to carry masks across
  frames.
- Frames with no readable tag get no mask.
