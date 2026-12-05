"""Merge SAM 2 segmentation rows with human annotations into tracks2d.

Reads output/p<NN>_multicam/seg/p<NN>_<cam>/<stem>/robots.csv (or the
--seg-root given) and output/p<NN>_multicam/annotations.jsonl, applies the
edits and writes output/p<NN>_multicam/tracks2d/p<NN>_<cam>/<stem>/robots.csv
in the same schema, so multiview_tracks.py consumes it unchanged with
--obs-root output/p<NN>_multicam/tracks2d.

Annotation actions (one JSON object per line, written by webapp/server.py):
  add        {cam, frame, robot, box:[x0,y0,x1,y1]}   a human box at a frame;
             centroid = box centre, source = human
  relabel    {cam, frame, from_robot, robot}            rename this robot's row
             at this frame (and, with span_s, every row within +-span_s)
  delete     {cam, frame, robot, span_s?}               drop the row(s)
  not_robot  same as delete

A human row at a frame replaces any machine row for the same robot there.

Usage:
    python reconstruction/tracks2d.py --parabola 1 [--seg-root output/vej02_dense]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAMS = ("blue_rod", "pink_rod", "blue_polka", "pink_polka", "black_polka", "body_cam")
FIELDS = ["frame", "time_s", "robot", "tags", "x0", "y0", "x1", "y1",
          "area_px", "cx", "cy", "sam_score", "source"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, required=True)
    ap.add_argument("--seg-root", help="default output/p<NN>_multicam/seg")
    ap.add_argument("--fps", type=float, default=50.0)
    args = ap.parse_args()
    n = args.parabola
    out_root = ROOT / f"output/p{n:02d}_multicam"
    seg_root = ROOT / (args.seg_root or f"output/p{n:02d}_multicam/seg")
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)

    ann = defaultdict(list)
    f = out_root / "annotations.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            if line.strip():
                a = json.loads(line)
                ann[a["cam"]].append(a)

    for cam in CAMS:
        if cam not in para["cameras"]:
            continue
        stem = Path(para["cameras"][cam]["file"]).stem
        src = seg_root / f"p{n:02d}_{cam}" / stem / "robots.csv"
        edits = ann.get(cam, [])
        if not src.exists() and not edits:
            continue
        rows = []
        if src.exists():
            with open(src) as fh:
                rows = [dict(r) for r in csv.DictReader(fh)]
        n_in = len(rows)
        # SAM 2 propagations from human boxes (propagate_box.py): a prop row
        # replaces any machine row for the same robot at the same frame
        n_prop = 0
        for pf in sorted((out_root / "prop" / cam).glob("*.csv")):
            with open(pf) as fh:
                prop = [dict(r) for r in csv.DictReader(fh)]
            taken = {(int(r["frame"]), r["robot"]) for r in prop}
            rows = [r for r in rows if (int(r["frame"]), r["robot"]) not in taken]
            rows += prop
            n_prop += len(prop)
        for a in sorted(edits, key=lambda a: a.get("ts", 0)):
            fr = int(a["frame"])
            span = int(round(float(a.get("span_s", 0)) * args.fps))
            def hits(r, robot):
                return r["robot"] == robot and abs(int(r["frame"]) - fr) <= span
            if a["action"] == "propagate":
                continue  # its rows arrive through prop/<cam>/<id>.csv
            elif a["action"] in ("delete", "not_robot"):
                rows = [r for r in rows if not hits(r, a["robot"])]
            elif a["action"] == "relabel":
                for r in rows:
                    if hits(r, a["from_robot"]):
                        r["robot"] = a["robot"]
                        r["source"] = "human"
            elif a["action"] == "add":
                x0, y0, x1, y1 = [float(v) for v in a["box"]]
                rows = [r for r in rows if not (r["robot"] == a["robot"] and int(r["frame"]) == fr)]
                rows.append({"frame": fr, "time_s": round(fr / args.fps, 4), "robot": a["robot"],
                             "tags": "", "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1),
                             "area_px": int((x1 - x0) * (y1 - y0)), "cx": round((x0 + x1) / 2, 1),
                             "cy": round((y0 + y1) / 2, 1), "sam_score": "", "source": "human"})
        rows.sort(key=lambda r: (int(r["frame"]), r["robot"]))
        dst = out_root / "tracks2d" / f"p{n:02d}_{cam}" / stem / "robots.csv"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(dst, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"{cam:12s} {n_in} machine rows + {n_prop} propagated + {len(edits)} edits -> {len(rows)} rows")


if __name__ == "__main__":
    main()
