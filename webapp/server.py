"""Local web app for inspecting and correcting the multi-camera reconstruction.

Serves one parabola's six synced camera views (proxy frames from
experiments/p01_extract_frames.py), the 2D tracks per camera (SAM 2 masks +
tag reads + human annotations), the 3D poses (reconstruction/multiview_tracks.py)
and lets a person add, relabel or delete robot boxes, then recompute.

Data layout (all under output/p<NN>_multicam/):
    frames/<cam>/{00001.jpg, meta.json}   proxy frames
    seg/p<NN>_<cam>/<stem>/robots.csv      SAM 2 output (falls back to output/vej02_dense)
    det/p<NN>_<cam>/<stem>/detections.csv  tag reads (falls back to output/vej02_para)
    annotations.jsonl                      append-only human edits
    tracks2d/p<NN>_<cam>/<stem>/robots.csv merged 2D tracks (seg + annotations)
    poses3d.csv, trajectories.json, report.json

Usage:
    python webapp/server.py --parabola 1          # http://127.0.0.1:8765
"""
import argparse
import csv
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
PY = sys.executable
CAMS = ("blue_rod", "pink_rod", "blue_polka", "pink_polka", "black_polka", "body_cam")
# saturated on purpose: overlays sit on white mattress / grey net footage
COLORS = {"Pembroke (Z3)": "#2b8cff", "Wakanda (Z4)": "#ff3d1f", "Dora (Z5)": "#19e07a",
          "Barbie (Z6)": "#ffd21f", "Midnight (Z1)": "#ff4fa3", "Sunset (Z7)": "#00b140",
          "Mermaid (Z10)": "#8a5cff", "Frozen (Z9)": "#ff1744", "Alpine (Z2)": "#9aa7b0",
          "Baja (Z8)": "#c48a3a"}

app = FastAPI(title="tumblenauts multicam")
STATE = {}
JOBS = {}


def load_context(n):
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())["halves"][para["half"]]["offsets_s"]
    # same preference as the recompute job, so frusta and points share one rig
    rig_path = next((ROOT / p for p in (f"rigs/p{n:02d}_rig_solution_refined.json",
                                        f"rigs/p{n:02d}_rig_solution.json",
                                        "rigs/vej02_rig_solution.json") if (ROOT / p).exists()))
    rig = json.loads(rig_path.read_text())
    layout = json.loads((ROOT / "rigs/vej02_flight_layout.json").read_text())
    fleet = {r["id"]: r["name"] for r in json.loads((ROOT / "rigs/zerog_fleet.json").read_text())["robots"]}
    rnd = layout["parabola_log_partial"].get(str(n), {}).get("derived", {}).get("round")
    robots = []
    if rnd is not None:
        ids = layout["fleet_rounds"][f"round_{rnd}"]
        robots = [f"{fleet[i.split()[0]]} ({i.split()[0]})" for i in ids["active"] + [ids["drifter"]]]
    out = ROOT / f"output/p{n:02d}_multicam"
    cams = {}
    for cam in CAMS:
        meta = out / "frames" / cam / "meta.json"
        if meta.exists():
            cams[cam] = json.loads(meta.read_text())
    static = {c: {"position": e["position_w"], "R": e["R"], "t": e["t"]}
              for c, e in rig["halves"][para["half"]]["cameras"].items()}
    return {"n": n, "para": para, "sync": sync, "out": out, "cams": cams, "robots": robots,
            "static_cams": static, "lens": rig["lens"], "tags": rig["tags"]}


def window_file(ctx, kind, cam):
    """Path to robots.csv / detections.csv for this camera, product first, legacy fallback."""
    n = ctx["n"]
    stem = Path(ctx["para"]["cameras"][cam]["file"]).stem
    if kind == "seg":
        cands = [ctx["out"] / "tracks2d" / f"p{n:02d}_{cam}" / stem / "robots.csv",
                 ctx["out"] / "seg" / f"p{n:02d}_{cam}" / stem / "robots.csv",
                 ROOT / "output/vej02_dense" / f"p{n:02d}_{cam}" / stem / "robots.csv"]
    else:
        cands = [ctx["out"] / "det" / f"p{n:02d}_{cam}" / stem / "detections.csv",
                 ROOT / "output/vej02_para" / f"p{n:02d}_{cam}" / stem / "detections.csv"]
    for c in cands:
        if c.exists():
            return c
    return None


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "static" / "index.html").read_text()


@app.get("/favicon.ico")
def favicon():
    return JSONResponse(status_code=204, content=None)


@app.get("/api/meta")
def meta():
    ctx = STATE["ctx"]
    para = ctx["para"]
    return {"parabola": ctx["n"], "half": para["half"],
            "ref_start_s": para["ref_start_s"], "ref_end_s": para["ref_end_s"],
            "pad_s": 5.0, "robots": ctx["robots"], "colors": COLORS,
            "cameras": ctx["cams"], "static_cams": ctx["static_cams"],
            "windows": para["cameras"], "offsets": {c: v["offset"] for c, v in ctx["sync"].items()},
            "lens": ctx["lens"], "anchor_tags": ctx["tags"]}


@app.get("/api/tracks2d/{cam}")
def tracks2d(cam: str):
    """Per-frame boxes for one camera, in 4K pixels, on the reference clock."""
    ctx = STATE["ctx"]
    if cam not in CAMS:
        raise HTTPException(404)
    off = ctx["sync"][cam]["offset"]
    rows = []
    f = seg_file = window_file(ctx, "seg", cam)
    if f is not None:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                rows.append({"frame": int(r["frame"]), "t_ref": round(float(r["time_s"]) + off, 3),
                             "robot": r["robot"], "box": [int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])],
                             "c": [float(r["cx"]), float(r["cy"])], "source": r.get("source", "tag"),
                             "tags": r.get("tags", "")})
    tags = []
    f = window_file(ctx, "det", cam)
    if f is not None:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if r.get("name"):
                    tags.append({"frame": int(r["frame"]), "t_ref": round(float(r["time_s"]) + off, 3),
                                 "robot": r["name"], "key": f"{r['family']}:{r['tag_id']}",
                                 "c": [float(r["cx"]), float(r["cy"])], "side": float(r["side_px"])})
    return {"camera": cam, "source_file": str(seg_file) if seg_file else None,
            "det_file": str(f) if f else None, "rows": rows, "tags": tags,
            "annotations": [a for a in read_annotations(ctx) if a["cam"] == cam]}


@app.get("/api/poses3d")
def poses3d():
    ctx = STATE["ctx"]
    f = ctx["out"] / "poses3d.csv"
    rows = []
    if f.exists():
        with open(f) as fh:
            for r in csv.DictReader(fh):
                rows.append({"t": float(r["t_ref_s"]), "robot": r["robot"],
                             "p": [float(r["x_m"]), float(r["y_m"]), float(r["z_m"])],
                             "tier": r["tier"], "e95": float(r["e95_m"]), "cams": r["cams"],
                             "axis": [float(r["ax"]), float(r["ay"]), float(r["az"])] if r["ax"] else None})
    rep = ctx["out"] / "report.json"
    return {"rows": rows, "report": json.loads(rep.read_text()) if rep.exists() else None}


@app.get("/api/bodycam_pose")
def bodycam_pose():
    ctx = STATE["ctx"]
    f = ctx["out"] / "cams/body_cam/pose.csv"
    if not f.exists():
        return {"rows": []}
    rows = []
    with open(f) as fh:
        for r in csv.DictReader(fh):
            rows.append({"t": float(r["t_ref_s"]), "pos": [float(r["cam_x"]), float(r["cam_y"]), float(r["cam_z"])],
                         "R": [float(r[f"r{i}"]) for i in range(1, 10)], "n_tags": int(r["n_tags"]),
                         "reproj": float(r["reproj_px"])})
    return {"rows": rows}


def read_annotations(ctx):
    f = ctx["out"] / "annotations.jsonl"
    if not f.exists():
        return []
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()]


@app.get("/api/annotations")
def annotations():
    return read_annotations(STATE["ctx"])


@app.post("/api/annotations")
def add_annotation(a: dict):
    """{cam, frame, t_ref, action: add|relabel|delete|not_robot, robot, box?, from_robot?, note?}"""
    ctx = STATE["ctx"]
    for k in ("cam", "frame", "action"):
        if k not in a:
            raise HTTPException(400, f"missing {k}")
    a["ts"] = time.time()
    a["id"] = f"{int(a['ts'] * 1000)}"
    with open(ctx["out"] / "annotations.jsonl", "a") as fh:
        fh.write(json.dumps(a) + "\n")
    return a


@app.delete("/api/annotations/{aid}")
def undo_annotation(aid: str):
    ctx = STATE["ctx"]
    f = ctx["out"] / "annotations.jsonl"
    keep = [a for a in read_annotations(ctx) if a["id"] != aid]
    f.write_text("".join(json.dumps(a) + "\n" for a in keep))
    return {"removed": aid, "remaining": len(keep)}


def run_job(name, cmd):
    log = STATE["ctx"]["out"] / f"job_{name}.log"
    JOBS[name] = {"status": "running", "started": time.time(), "log": str(log), "cmd": cmd}

    def go():
        with open(log, "w") as fh:
            r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, text=True)
        JOBS[name]["status"] = "done" if r.returncode == 0 else f"failed ({r.returncode})"
        JOBS[name]["ended"] = time.time()
    threading.Thread(target=go, daemon=True).start()
    return JOBS[name]


@app.post("/api/jobs/recompute")
def recompute():
    """Merge annotations into tracks2d, then re-run the multi-view solver."""
    ctx = STATE["ctx"]
    n = ctx["n"]
    if JOBS.get("recompute", {}).get("status") == "running":
        return JOBS["recompute"]
    extra = []
    pose = ctx["out"] / "cams/body_cam/pose.csv"
    if pose.exists():
        extra += ["--moving-cam", f"body_cam=output/p{n:02d}_multicam/cams/body_cam/pose.csv"]
    seg_root = f"output/p{n:02d}_multicam/seg"
    det_root = f"output/p{n:02d}_multicam/det"
    if not (ctx["out"] / "seg").exists():
        seg_root, det_root = "output/vej02_dense", "output/vej02_para"
    grid = "0.04" if (ctx["out"] / "seg").exists() else "0.1"
    # per-parabola rig (cameras drift ~1 deg over a half; net tags move): prefer
    # the refined in-window solve, then the in-window solve, then the shipped rig
    for rig in (f"rigs/p{n:02d}_rig_solution_refined.json", f"rigs/p{n:02d}_rig_solution.json"):
        if (ROOT / rig).exists():
            extra += ["--rig", rig]
            break
    cmd = [PY, "reconstruction/tracks2d.py", "--parabola", str(n), "--seg-root", seg_root, "&&",
           PY, "reconstruction/multiview_tracks.py", "--parabola", str(n),
           "--obs-root", f"output/p{n:02d}_multicam/tracks2d", "--det-root", det_root,
           "--grid-dt", grid, *extra]
    return run_job("recompute", ["bash", "-c", " ".join(cmd)])


@app.post("/api/jobs/propagate")
def propagate(a: dict):
    """{cam, frame, robot, box, forward_s?, backward_s?}: SAM 2 from a human box."""
    ctx = STATE["ctx"]
    n = ctx["n"]
    for k in ("cam", "frame", "robot", "box"):
        if k not in a:
            raise HTTPException(400, f"missing {k}")
    cam = a["cam"]
    folder = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
              "pink_polka": "PinkPolka", "black_polka": "BlackPolka", "body_cam": "Black"}[cam]
    video = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos") / folder / ctx["para"]["cameras"][cam]["file"]
    aid = f"{int(time.time() * 1000)}"
    rec = {**a, "action": "propagate", "ts": time.time(), "id": aid}
    with open(ctx["out"] / "annotations.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    cmd = [PY, "reconstruction/propagate_box.py", "--video", str(video), "--cam", cam,
           "--frame", str(int(a["frame"])), "--box", *[str(float(v)) for v in a["box"]],
           "--robot", a["robot"], "--forward-s", str(a.get("forward_s", 8)),
           "--backward-s", str(a.get("backward_s", 4)),
           "--out", f"output/p{n:02d}_multicam/prop/{cam}", "--id", aid]
    if (ROOT / "models/sam3.pt").exists():
        cmd += ["--sam3", "models/sam3.pt"]
    return run_job(f"propagate_{aid}", cmd)


@app.get("/api/prop/{cam}")
def prop_rows(cam: str):
    """Propagated rows for a camera (for the overlay), on the reference clock."""
    ctx = STATE["ctx"]
    off = ctx["sync"][cam]["offset"]
    rows = []
    for pf in sorted((ctx["out"] / "prop" / cam).glob("*.csv")):
        with open(pf) as fh:
            for r in csv.DictReader(fh):
                rows.append({"frame": int(r["frame"]), "t_ref": round(float(r["time_s"]) + off, 3),
                             "robot": r["robot"], "box": [int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])],
                             "c": [float(r["cx"]), float(r["cy"])], "source": r["source"], "tags": ""})
    return {"camera": cam, "rows": rows}


@app.get("/api/jobs")
def jobs():
    out = {}
    for k, v in JOBS.items():
        tail = ""
        if Path(v["log"]).exists():
            tail = Path(v["log"]).read_text()[-2000:]
        out[k] = {**v, "tail": tail}
    return out


@app.get("/api/export/poses3d.csv")
def export_poses():
    f = STATE["ctx"]["out"] / "poses3d.csv"
    if not f.exists():
        raise HTTPException(404)
    # read the bytes first: FileResponse's Content-Length races a recompute rewriting the file
    return Response(f.read_bytes(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="p{STATE["ctx"]["n"]:02d}_poses3d.csv"'})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, default=1)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    STATE["ctx"] = load_context(args.parabola)
    frames = STATE["ctx"]["out"] / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    app.mount("/frames", StaticFiles(directory=str(frames)), name="frames")
    app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")
    import uvicorn
    print(f"p{args.parabola:02d}: cameras with proxy frames: {sorted(STATE['ctx']['cams'])}")
    print(f"open http://127.0.0.1:{args.port}")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
