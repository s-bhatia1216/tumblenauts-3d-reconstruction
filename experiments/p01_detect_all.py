"""Stage B/C detection for the p01 multi-camera product: all six cameras.

Robot tags (tag16h5 + tag25h9) at 25 Hz (stride 2 of 50 fps) over the p01
window [start-5 s, end+5 s] on the five rig cameras AND the body cam, plus
tag36h11 anchor tags on the body cam at 25 Hz for its per-frame pose.

Outputs (same layout multiview_tracks.py reads):
    output/p01_multicam/det/p01_<cam>/<stem>/detections.csv      robot tags
    output/p01_multicam/anchors/p01_body_cam/<stem>/detections.csv  anchors
Log: logs/p01_detect_all.log  (watch: tail -f logs/p01_detect_all.log)
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
PY = "/Users/sonalbhatia/miniconda3/envs/tumblenauts/bin/python"
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka", "body_cam": "Black"}
import sys  # noqa: E402
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1      # parabola number
STRIDE = 2

para = next(p for p in json.loads((REPO / "rigs/vej02_parabolas.json").read_text())["parabolas"]
            if p["parabola"] == N)
jobs = []
for cam, folder in FOLDERS.items():
    c = para["cameras"][cam]
    video = ROOT / folder / c["file"]
    s, e = max(c["start_s"] - 5, 0), c["end_s"] + 5
    jobs.append(("robots", cam, video, s, e))
c = para["cameras"]["body_cam"]
jobs.append(("anchors", "body_cam", ROOT / "Black" / c["file"], max(c["start_s"] - 5, 0), c["end_s"] + 5))

t0 = time.time()
for i, (kind, cam, video, s, e) in enumerate(jobs, 1):
    out = REPO / f"output/p{N:02d}_multicam" / ("det" if kind == "robots" else "anchors") / f"p{N:02d}_{cam}"
    done = out / video.stem / "detections.csv"
    if done.exists() and (out / video.stem / "progress.json").exists() and \
            json.loads((out / video.stem / "progress.json").read_text()).get("done"):
        print(f"[{i}/{len(jobs)}] skip {kind} {cam} (done)", flush=True)
        continue
    print(f"[{i}/{len(jobs)}] {kind} {cam} {s:.1f}-{e:.1f}s  ({(time.time()-t0)/60:.0f} min elapsed)", flush=True)
    cmd = [PY, str(REPO / "reconstruction/detect_tags.py"), str(video),
           "--out", str(out), "--stride", str(STRIDE),
           "--start-s", f"{s:.2f}", "--end-s", f"{e:.2f}", "--decimate", "1.0"]
    if kind == "robots":
        cmd += ["--robots", str(REPO / "robots_zerog.json"), "--min-side", "20"]
    else:
        cmd += ["--families", "tag36h11", "--min-side", "20", "--robots", ""]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if "tag seen" in l or "frame " in l]
    print("   " + (tail[-1].strip() if tail else r.stdout.strip()[-200:]), flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-400:]}", flush=True)
print(f"P{N:02d} DETECTION DONE in {(time.time()-t0)/60:.0f} min", flush=True)
