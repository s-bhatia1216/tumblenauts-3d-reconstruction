"""Robot-tag detection inside the 0g windows for the three polka cameras.

Same recipe as vej02_detect_robots.py (rod cameras): detect_tags.py per
(parabola, camera) over [start-5s, end+5s] at 10 Hz, output
output/vej02_para/p<NN>_<camera>/<stem>/detections.csv. Run to completion
before any segmentation consumes the detections (they are written
incrementally).
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
PY = "/Users/sonalbhatia/miniconda3/envs/tumblenauts/bin/python"
FOLDERS = {"blue_polka": "BluePolka", "pink_polka": "PinkPolka",
           "black_polka": "BlackPolka"}

table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
jobs = []
for p in table["parabolas"]:
    for cam, folder in FOLDERS.items():
        c = p["cameras"][cam]
        jobs.append((p["parabola"], cam, ROOT / folder / c["file"],
                     max(c["start_s"] - 5, 0), c["end_s"] + 5))
print(f"{len(jobs)} detection windows", flush=True)
t0 = time.time()
for i, (n, cam, video, s, e) in enumerate(jobs, 1):
    out = REPO / "output/vej02_para" / f"p{n:02d}_{cam}"
    done = out / video.stem / "detections.csv"
    if done.exists():
        print(f"[{i}/{len(jobs)}] skip p{n:02d} {cam}", flush=True)
        continue
    print(f"[{i}/{len(jobs)}] p{n:02d} {cam} {s:.1f}-{e:.1f}s "
          f"({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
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
print("POLKA DETECTION DONE", flush=True)
