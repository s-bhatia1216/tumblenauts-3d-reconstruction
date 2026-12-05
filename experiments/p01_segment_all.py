"""Stage B segmentation for the p01 multi-camera product: all six cameras.

SAM 2 masks prompted from the 25 Hz tag reads (output/p01_multicam/det),
coasting forward for up to 10 s past the last tag read on a 2-frame grid,
with the SAM 3 drift gate. Run only after experiments/p01_detect_all.py has
printed "P01 DETECTION DONE" (detections.csv is written incrementally).

Outputs output/p01_multicam/seg/p01_<cam>/<stem>/{robots.csv, masks/, ...}
Log: logs/p01_segment_all.log  (watch: tail -f logs/p01_segment_all.log,
or python reconstruction/progress.py output/p01_multicam/seg/p01_*/*)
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
COAST_S = 10
GRID = 2

log = REPO / f"logs/p{N:02d}_detect_all.log"
if not (log.exists() and "DETECTION DONE" in log.read_text()):
    raise SystemExit(f"detection not finished: run experiments/p01_detect_all.py {N} first")

para = next(p for p in json.loads((REPO / "rigs/vej02_parabolas.json").read_text())["parabolas"]
            if p["parabola"] == N)
t0 = time.time()
cams = list(FOLDERS)
for i, cam in enumerate(cams, 1):
    c = para["cameras"][cam]
    video = ROOT / FOLDERS[cam] / c["file"]
    det = REPO / f"output/p{N:02d}_multicam/det/p{N:02d}_{cam}" / video.stem / "detections.csv"
    out = REPO / f"output/p{N:02d}_multicam/seg/p{N:02d}_{cam}"
    prog = out / video.stem / "progress.json"
    if prog.exists() and json.loads(prog.read_text()).get("done"):
        print(f"[{i}/{len(cams)}] skip {cam} (done)", flush=True)
        continue
    if not det.exists() or len(det.read_text().splitlines()) < 2:
        print(f"[{i}/{len(cams)}] skip {cam} (no tag detections)", flush=True)
        continue
    print(f"[{i}/{len(cams)}] {cam}  ({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
    r = subprocess.run([PY, str(REPO / "reconstruction/segment_robots.py"), str(video),
                        "--out", str(out), "--detections", str(det),
                        "--robots", str(REPO / "robots_zerog.json"),
                        "--coast-s", str(COAST_S), "--grid", str(GRID),
                        "--sam3", str(REPO / "models/sam3.pt"), "--device", "mps"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    print("   " + (tail[-1] if tail else "no output"), flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-400:]}", flush=True)
print(f"P01 SEGMENTATION DONE in {(time.time() - t0) / 60:.0f} min", flush=True)
