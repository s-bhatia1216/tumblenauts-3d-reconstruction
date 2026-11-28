"""Robot-tag detection inside the 0g windows, rod cameras first.

For every parabola, runs detect_tags.py on each rod camera's file over
[start-5s, end+5s] at 10 Hz (stride 5 at 50 fps), one output dir per
(parabola, camera): output/vej02_para/p<NN>_<camera>/<stem>/detections.csv
"""
import json
import subprocess
import sys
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
        jobs.append((p["parabola"], cam, ROOT / folder / c["file"],
                     max(c["start_s"] - 5, 0), c["end_s"] + 5))
print(f"{len(jobs)} detection windows", flush=True)
for n, cam, video, s, e in jobs:
    out = REPO / "output/vej02_para" / f"p{n:02d}_{cam}"
    done = out / video.stem / "detections.csv"
    if done.exists():
        print(f"skip p{n:02d} {cam}", flush=True)
        continue
    print(f"== p{n:02d} {cam} {s:.1f}-{e:.1f}s", flush=True)
    r = subprocess.run([PY, str(REPO / "reconstruction/detect_tags.py"), str(video),
                        "--robots", str(REPO / "robots_zerog.json"),
                        "--out", str(out), "--stride", "5",
                        "--start-s", f"{s:.2f}", "--end-s", f"{e:.2f}",
                        "--min-side", "20", "--decimate", "1.0"],
                       cwd=REPO, capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if "tag seen" in l]
    print(f"   {tail[-1].strip() if tail else r.stdout.strip()[-200:]}", flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-300:]}", flush=True)
print("ROBOT DETECTION DONE", flush=True)
