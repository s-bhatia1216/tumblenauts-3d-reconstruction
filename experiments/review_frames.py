"""Draw tracked 2D centroids (tracks2d) on proxy frames for a visual review.

python frames.py <parabola> <cam> <t_ref...> --out dir [--robots A B] [--crop cx,cy,half]
Writes <out>/pNN_<cam>_<t>.png with each robot's centroid and label; prints the rows used.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/Users/sonalbhatia/Desktop/tumblenauts/tumblenauts-3d-reconstruction")
COL = {"Pembroke (Z3)": (255, 0, 255), "Wakanda (Z4)": (0, 200, 255), "Dora (Z5)": (0, 255, 0),
       "Barbie (Z6)": (255, 128, 0), "Midnight (Z1)": (255, 255, 0), "Sunset (Z7)": (0, 128, 255),
       "Mermaid (Z10)": (200, 0, 100), "Frozen (Z9)": (255, 255, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parabola", type=int)
    ap.add_argument("cam")
    ap.add_argument("times", nargs="+", type=float)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robots", nargs="*")
    ap.add_argument("--crop", help="cx,cy,half in full-res px")
    ap.add_argument("--tree", default="tracks2d", help="tracks2d | seg | dense")
    a = ap.parse_args()
    n, cam = a.parabola, a.cam
    out = ROOT / f"output/p{n:02d}_multicam"
    meta = json.loads((out / f"frames/{cam}/meta.json").read_text())
    para = next(p for p in json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())["parabolas"] if p["parabola"] == n)
    stem = Path(para["cameras"][cam]["file"]).stem
    if a.tree == "dense":
        csvp = ROOT / f"output/vej02_dense/p{n:02d}_{cam}/{stem}/robots.csv"
    else:
        csvp = out / f"{a.tree}/p{n:02d}_{cam}/{stem}/robots.csv"
    rows = list(csv.DictReader(open(csvp)))
    off = meta["offset_to_ref_s"]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for t in a.times:
        t_cam = t - off
        k = int(round((t_cam - meta["t_cam_start_s"]) * meta["proxy_fps"])) + 1
        f = out / f"frames/{cam}/{k:05d}.jpg"
        if not f.exists():
            print(f"{t}: no proxy frame {f}")
            continue
        img = cv2.imread(str(f))
        s = meta["scale"]
        near = [r for r in rows if abs(float(r["time_s"]) - t_cam) <= 0.06
                and (not a.robots or r["robot"] in a.robots)]
        print(f"t_ref {t} (cam {t_cam:.2f}, proxy {k}):")
        for r in near:
            cx, cy = float(r["cx"]) / s, float(r["cy"]) / s
            col = COL.get(r["robot"], (0, 0, 255))
            cv2.circle(img, (int(cx), int(cy)), 6, col, 2)
            if r.get("x0"):
                cv2.rectangle(img, (int(float(r["x0"]) / s), int(float(r["y0"]) / s)),
                              (int(float(r["x1"]) / s), int(float(r["y1"]) / s)), col, 1)
            cv2.putText(img, r["robot"].split(" ")[0] + f" {r.get('source','')}", (int(cx) + 8, int(cy) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
            print(f"   {r['robot']:15s} src {r.get('source',''):6s} cx {float(r['cx']):7.1f} cy {float(r['cy']):7.1f} "
                  f"area {r.get('area_px','')}")
        if a.crop:
            cx, cy, h = [float(v) for v in a.crop.split(",")]
            cx, cy, h = cx / s, cy / s, h / s
            x0, y0 = int(max(0, cx - h)), int(max(0, cy - h))
            img = img[y0:int(cy + h), x0:int(cx + h)]
            img = cv2.resize(img, None, fx=2, fy=2)
        p = Path(a.out) / f"p{n:02d}_{cam}_{t:.2f}.png"
        cv2.imwrite(str(p), img)
        print(f"   -> {p}")


if __name__ == "__main__":
    main()
