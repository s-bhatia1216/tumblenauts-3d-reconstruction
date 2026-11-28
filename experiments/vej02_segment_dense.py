"""Coast-mode SAM2 segmentation for every 0g window, both rod cameras.

Reuses the tag detections already in output/vej02_para/, writes dense
segmentations (--coast-s 4) to output/vej02_dense/<window>/<stem>/.
Skips windows whose dense robots.csv already exists (p06 was the pilot).
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
PY = "/Users/sonalbhatia/miniconda3/envs/tumblenauts/bin/python"
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink"}

table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
jobs = []
for p in table["parabolas"]:
    for cam, folder in FOLDERS.items():
        c = p["cameras"][cam]
        jobs.append((p["parabola"], cam, ROOT / folder / c["file"]))

t0 = time.time()
for i, (n, cam, video) in enumerate(jobs):
    key = f"p{n:02d}_{cam}"
    det = REPO / "output/vej02_para" / key / video.stem / "detections.csv"
    out = REPO / "output/vej02_dense" / key
    if (out / video.stem / "robots.csv").exists():
        print(f"skip {key} (already dense)", flush=True)
        continue
    print(f"== {key}  [{i}/{len(jobs)}  {(time.time()-t0)/60:.0f} min]", flush=True)
    r = subprocess.run([PY, str(REPO / "reconstruction/segment_robots.py"), str(video),
                        "--out", str(out), "--detections", str(det),
                        "--robots", str(REPO / "robots_zerog.json"),
                        "--coast-s", "4", "--device", "mps"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    print("   " + (tail[-1] if tail else "no output"), flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-300:]}", flush=True)
print(f"DENSE SEGMENTATION DONE in {(time.time()-t0)/60:.0f} min", flush=True)
