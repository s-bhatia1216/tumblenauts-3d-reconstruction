"""One parabola, all six cameras, end to end: videos in, poses out.

Runs the multicam stages in order, skipping stages whose outputs exist:

  anchors    in-window tag36h11 reads on the 5 static cameras  (p01_detect_anchors.py)
  rig        per-parabola camera poses from those anchors       (rig_bundle.py)
  detect     robot tags at 25 Hz on 6 cameras + body-cam anchors (p01_detect_all.py)
  frames     960x540 proxy frames for the web app               (p01_extract_frames.py)
  bodycam    per-frame body-cam pose from its anchors           (moving_camera_pose.py)
  segment    SAM 2 masks, coast 10 s, SAM 3 gate, 6 cameras     (p01_segment_all.py, hours)
  tracks2d   merge masks + human edits                          (tracks2d.py)
  solve      multi-view poses at 25 Hz                          (multiview_tracks.py)
  refine     floor-camera poses on the rod-pair points, validated (refine_rig_robots.py)
  resolve    solve again with the refined rig
  validate   tier errors, leave-one-camera-out, coverage        (p01_validate.py)

Outputs under output/p<NN>_multicam/ (poses3d.csv is the deliverable) and
rigs/p<NN>_rig_solution[_refined].json. Log: logs/p<NN>_pipeline.log.

Usage:
    caffeinate -i python experiments/run_parabola.py --parabola 1 > logs/p01_pipeline.log 2>&1 &
    tail -f logs/p01_pipeline.log
    python experiments/run_parabola.py --parabola 1 --stages solve refine resolve validate
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
STAGES = ("anchors", "rig", "detect", "frames", "bodycam", "segment", "tracks2d",
          "solve", "refine", "resolve", "validate")


def run(cmd, log_name):
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=REPO, capture_output=True, text=True)
    tail = (r.stdout.strip().splitlines() or [""])[-3:]
    print("   " + "\n   ".join(tail), flush=True)
    if r.returncode != 0:
        print(f"   FAILED ({(time.time()-t0)/60:.1f} min): {r.stderr.strip()[-600:]}", flush=True)
        raise SystemExit(f"{log_name} failed")
    print(f"   ok ({(time.time()-t0)/60:.1f} min)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, required=True)
    ap.add_argument("--stages", nargs="*", default=list(STAGES))
    ap.add_argument("--force", action="store_true", help="re-run stages whose outputs exist")
    args = ap.parse_args()
    chk = subprocess.run([PY, "-c", "import scipy.sparse.linalg, cv2, torch, pupil_apriltags"],
                         capture_output=True, text=True)
    if chk.returncode:
        raise SystemExit(f"{PY} cannot import the pipeline deps:\n{chk.stderr.strip()[-300:]}\n"
                         "Run with the tumblenauts env, e.g. `conda run -n tumblenauts python "
                         "experiments/run_parabola.py ...` or activate it first.")
    n = args.parabola
    out = REPO / f"output/p{n:02d}_multicam"
    out.mkdir(parents=True, exist_ok=True)
    table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)
    sync = json.loads((REPO / "output/flight_sync/sync.json").read_text())["halves"][para["half"]]["offsets_s"]
    rig = REPO / f"rigs/p{n:02d}_rig_solution.json"
    rig_ref = REPO / f"rigs/p{n:02d}_rig_solution_refined.json"
    body_pose = out / "cams/body_cam/pose.csv"
    body_stem = Path(para["cameras"]["body_cam"]["file"]).stem

    def want(stage, done):
        if stage not in args.stages:
            return False
        if done and not args.force:
            print(f"== {stage}: done, skipped", flush=True)
            return False
        print(f"== {stage}", flush=True)
        return True

    if want("anchors", (out / "anchors_rig").exists() and len(list((out / "anchors_rig").glob("*.json"))) >= 5):
        run([PY, "experiments/p01_detect_anchors.py", n], "anchors")
    if want("rig", rig.exists()):
        run([PY, "reconstruction/rig_bundle.py", "--detections", f"output/p{n:02d}_multicam/anchors_rig",
             "--out", f"rigs/p{n:02d}_rig_solution.json", "--half-names", para["half"]], "rig")
    det_log = REPO / f"logs/p{n:02d}_detect_all.log"
    if want("detect", det_log.exists() and "DETECTION DONE" in det_log.read_text()):
        with open(det_log, "w") as fh:
            subprocess.run([PY, "experiments/p01_detect_all.py", str(n)], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        print("   " + det_log.read_text().strip().splitlines()[-1], flush=True)
    if want("frames", (out / "frames/body_cam/meta.json").exists()):
        run([PY, "experiments/p01_extract_frames.py", n], "frames")
    if want("bodycam", body_pose.exists()):
        det = out / "anchors" / f"p{n:02d}_body_cam" / body_stem / "detections.csv"
        run([PY, "reconstruction/moving_camera_pose.py", det, "--rig", rig if rig.exists() else "rigs/vej02_rig_solution.json",
             "--offset", sync["body_cam"]["offset"], "--out", f"output/p{n:02d}_multicam/cams/body_cam/pose.csv"], "bodycam")
    seg_log = REPO / f"logs/p{n:02d}_segment_all.log"
    if want("segment", seg_log.exists() and "SEGMENTATION DONE" in seg_log.read_text()):
        with open(seg_log, "w") as fh:
            subprocess.run([PY, "experiments/p01_segment_all.py", str(n)], cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        print("   " + seg_log.read_text().strip().splitlines()[-1], flush=True)
    seg_root = f"output/p{n:02d}_multicam/seg" if (out / "seg").exists() else "output/vej02_dense"
    det_root = f"output/p{n:02d}_multicam/det" if (out / "det").exists() else "output/vej02_para"
    grid = "0.04" if (out / "seg").exists() else "0.1"
    if want("tracks2d", False):
        run([PY, "reconstruction/tracks2d.py", "--parabola", n, "--seg-root", seg_root], "tracks2d")
    common = ["--parabola", n, "--obs-root", f"output/p{n:02d}_multicam/tracks2d", "--det-root", det_root, "--grid-dt", grid]
    if body_pose.exists():
        common += ["--moving-cam", f"body_cam=output/p{n:02d}_multicam/cams/body_cam/pose.csv"]
    base_rig = rig if rig.exists() else REPO / "rigs/vej02_rig_solution.json"
    if want("solve", False):
        run([PY, "reconstruction/multiview_tracks.py", *common, "--rig", base_rig.relative_to(REPO)], "solve")
    if want("refine", False):
        run([PY, "reconstruction/refine_rig_robots.py", "--rig", base_rig.relative_to(REPO),
             "--anchors", f"output/p{n:02d}_multicam/anchors_rig" if (out / "anchors_rig").exists() else "output/flight_anchors",
             "--obs-root", f"output/p{n:02d}_multicam/tracks2d",
             "--poses3d", f"output/p{n:02d}_multicam/poses3d.csv", "--out", rig_ref.relative_to(REPO)], "refine")
    if want("resolve", False) and rig_ref.exists():
        run([PY, "reconstruction/multiview_tracks.py", *common, "--rig", rig_ref.relative_to(REPO)], "resolve")
    if want("validate", False):
        extra = ["--moving-cam", f"body_cam=output/p{n:02d}_multicam/cams/body_cam/pose.csv"] if body_pose.exists() else []
        used_rig = rig_ref if rig_ref.exists() and "resolve" in args.stages else base_rig
        run([PY, "experiments/p01_validate.py", "--parabola", n, "--grid-dt", grid, "--rig", used_rig.relative_to(REPO),
             "--obs-root", f"output/p{n:02d}_multicam/tracks2d", "--det-root", det_root, *extra], "validate")
    print(f"P{n:02d} PIPELINE DONE -> {out}/poses3d.csv", flush=True)


if __name__ == "__main__":
    main()
