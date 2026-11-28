"""SAM2 whole-robot segmentation for every 0g window on the rod cameras.

Consumes the per-window tag detections written by detect_robots_flight.py
(waiting for each window's detections.csv to appear, so it can run alongside
the detection pass), and runs segment_robots.py on each window directory.
Masks + robots.csv land next to the detections:
    output/vej02_para/p<NN>_<camera>/<stem>/{masks/, robots.csv, segmented.mp4}
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
PY = "/Users/sonalbhatia/miniconda3/envs/tumblenauts/bin/python"
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink"}
WAIT_TIMEOUT_S = 3 * 3600

table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
jobs = []
for p in table["parabolas"]:
    for cam, folder in FOLDERS.items():
        c = p["cameras"][cam]
        video = ROOT / folder / c["file"]
        out = REPO / "output/vej02_para" / f"p{p['parabola']:02d}_{cam}"
        jobs.append((p["parabola"], cam, video, out))

t0 = time.time()
for n, cam, video, out in jobs:
    det = out / video.stem / "detections.csv"
    robots_csv = out / video.stem / "robots.csv"
    if robots_csv.exists():
        print(f"skip p{n:02d} {cam} (already segmented)", flush=True)
        continue
    while not det.exists():
        if time.time() - t0 > WAIT_TIMEOUT_S:
            print(f"TIMEOUT waiting for {det}", flush=True)
            raise SystemExit(1)
        time.sleep(60)
    time.sleep(5)   # let the writer finish the csv
    print(f"== p{n:02d} {cam}", flush=True)
    r = subprocess.run([PY, str(REPO / "reconstruction/segment_robots.py"), str(video),
                        "--out", str(out), "--robots", str(REPO / "robots_zerog.json"),
                        "--stride", "1", "--device", "mps"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    print("   " + (tail[-1] if tail else "no output"), flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-300:]}", flush=True)
print("SEGMENTATION DONE", flush=True)
