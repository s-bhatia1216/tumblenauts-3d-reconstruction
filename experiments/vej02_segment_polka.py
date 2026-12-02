"""Coast-mode SAM2 segmentation for every 0g window, polka cameras.

Same recipe as vej02_segment_dense.py (rod cameras): reuses the tag
detections in output/vej02_para/p<NN>_<cam>/, writes dense segmentations
(--coast-s 4) to output/vej02_dense/<window>/<stem>/. Run only after
vej02_detect_polka.py has printed POLKA DETECTION DONE -- detections.csv is
written incrementally and must not be consumed mid-write. Windows whose
detection produced no robot tags are skipped (nothing to segment).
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
        jobs.append((p["parabola"], cam, ROOT / folder / c["file"]))

t0 = time.time()
for i, (n, cam, video) in enumerate(jobs, 1):
    key = f"p{n:02d}_{cam}"
    det = REPO / "output/vej02_para" / key / video.stem / "detections.csv"
    out = REPO / "output/vej02_dense" / key
    if (out / video.stem / "robots.csv").exists():
        print(f"[{i}/{len(jobs)}] skip {key} (already dense)", flush=True)
        continue
    if not det.exists() or len(det.read_text().splitlines()) < 2:
        print(f"[{i}/{len(jobs)}] skip {key} (no tag detections)", flush=True)
        continue
    print(f"== {key}  [{i}/{len(jobs)}  {(time.time() - t0) / 60:.0f} min]", flush=True)
    r = subprocess.run([PY, str(REPO / "reconstruction/segment_robots.py"), str(video),
                        "--out", str(out), "--detections", str(det),
                        "--robots", str(REPO / "robots_zerog.json"),
                        "--coast-s", "4", "--device", "mps"],
                       cwd=REPO, capture_output=True, text=True)
    tail = r.stdout.strip().splitlines()
    print("   " + (tail[-1] if tail else "no output"), flush=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr.strip()[-300:]}", flush=True)
print(f"POLKA SEGMENTATION DONE in {(time.time() - t0) / 60:.0f} min", flush=True)
