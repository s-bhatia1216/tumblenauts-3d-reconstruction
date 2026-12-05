"""Proxy frames for the annotation web app: 960x540 JPEGs at 25 Hz, six cameras.

Each camera's p01 window [start-5 s, end+5 s] is decoded once (VideoToolbox)
into output/p01_multicam/frames/<cam>/%05d.jpg plus meta.json mapping proxy
index k -> camera time (t_cam = t_start + k/25) and reference time.
Log: logs/p01_extract_frames.log  (watch: tail -f logs/p01_extract_frames.log)
"""
import json
import subprocess
import time
from pathlib import Path

REPO = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
FFMPEG = "/Users/sonalbhatia/miniconda3/envs/cos429/bin/ffmpeg"
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka", "body_cam": "Black"}
import sys  # noqa: E402
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1      # parabola number
FPS, W, H, PAD = 25, 960, 540, 5.0

para = next(p for p in json.loads((REPO / "rigs/vej02_parabolas.json").read_text())["parabolas"]
            if p["parabola"] == N)
sync = json.loads((REPO / "output/flight_sync/sync.json").read_text())["halves"][para["half"]]["offsets_s"]
t0 = time.time()
for i, (cam, folder) in enumerate(FOLDERS.items(), 1):
    c = para["cameras"][cam]
    out = REPO / f"output/p{N:02d}_multicam/frames/{cam}"
    meta = out / "meta.json"
    if meta.exists():
        print(f"[{i}/{len(FOLDERS)}] skip {cam} (done)", flush=True)
        continue
    out.mkdir(parents=True, exist_ok=True)
    start, dur = max(c["start_s"] - PAD, 0), (c["end_s"] + PAD) - max(c["start_s"] - PAD, 0)
    print(f"[{i}/{len(FOLDERS)}] {cam} {start:.2f}s +{dur:.1f}s  ({(time.time()-t0)/60:.1f} min elapsed)", flush=True)
    cmd = [FFMPEG, "-v", "error", "-y", "-hwaccel", "videotoolbox",
           "-ss", f"{start:.4f}", "-t", f"{dur:.4f}", "-i", str(ROOT / folder / c["file"]),
           "-vf", f"fps={FPS},scale={W}:{H}", "-q:v", "4", str(out / "%05d.jpg")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"   FAILED: {r.stderr[-400:]}", flush=True)
        continue
    n = len(list(out.glob("*.jpg")))
    meta.write_text(json.dumps({"camera": cam, "file": c["file"], "proxy_fps": FPS,
                                "source_fps": 50, "width": W, "height": H, "scale": 3840 / W,
                                "t_cam_start_s": start, "n_frames": n,
                                "offset_to_ref_s": sync[cam]["offset"],
                                "note": "proxy k (1-based file index) -> t_cam = t_cam_start_s + (k-1)/proxy_fps; "
                                        "t_ref = t_cam + offset_to_ref_s; source frame = round(t_cam*50)"}, indent=1))
    print(f"   {n} frames", flush=True)
print(f"P01 FRAMES DONE in {(time.time()-t0)/60:.1f} min", flush=True)
