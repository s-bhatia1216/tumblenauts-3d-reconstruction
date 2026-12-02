"""Independent accuracy check of the whole-robot mask tracks.

At every instant where the same robot tag was read by BOTH rod cameras,
triangulate the tag center from raw corner geometry (no SAM2 involved) and
compare it with the mask-centroid track point at the same grid time. The
distance should cluster at the physical tag-to-centroid offset and stay
within the robot's own radius.

Result on the VEJ02 flight (2026-11-26 processing): 494 comparisons,
median 1.4 cm, 90th pct 5.5 cm, 99.8% within 10 cm.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "reconstruction"))
from triangulate_robots import load_rig, make_ray, cross_rays  # noqa: E402

K, D, rig_cams = load_rig(REPO / "rigs/vej02_rig_solution.json")
table = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())
FPS = table.get("fps", 50)
sync = json.loads((REPO / "output/flight_sync/sync.json").read_text())
tag2robot = {t: r for r, ts in json.loads((REPO / "robots_zerog.json").read_text()).items()
             for t in ts}

diffs = []
for para in table["parabolas"]:
    n, half = para["parabola"], para["half"]
    offs = sync["halves"][half]["offsets_s"]
    cams = {}
    for cam in ("blue_rod", "pink_rod"):
        stem = Path(para["cameras"][cam]["file"]).stem
        d = {}
        det = REPO / f"output/vej02_para/p{n:02d}_{cam}/{stem}/detections.csv"
        for r in csv.DictReader(open(det)):
            key = f"{r['family']}:{r['tag_id']}"
            rob = tag2robot.get(key)
            if rob is None:
                continue
            c = np.float32(json.loads(r["corners"])).mean(axis=0)
            t = float(r["frame"]) / FPS + offs[cam]["offset"]
            d[(rob, key, round(t * 10))] = c
        cams[cam] = d
    trk = {}
    for r in csv.DictReader(open(REPO / f"tracks/vej02_tracks/p{n:02d}.csv")):
        if r.get("tier", "trusted") != "trusted":
            continue
        trk[(r["robot"], round(float(r["t_ref_s"]) * 10))] = np.array(
            [float(r["x_m"]), float(r["y_m"]), float(r["z_m"])])
    for (rob, key, tt), pxa in cams["blue_rod"].items():
        pxb = cams["pink_rod"].get((rob, key, tt))
        w = trk.get((rob, tt))
        if pxb is None or w is None:
            continue
        p1, d1 = make_ray(K, D, *rig_cams[half]["blue_rod"], pxa)
        p2, d2 = make_ray(K, D, *rig_cams[half]["pink_rod"], pxb)
        tagw, gap, st = cross_rays(p1, d1, p2, d2)
        if gap > 0.03 or not (0.3 < st[0] < 8):
            continue
        diffs.append(np.linalg.norm(tagw - w))

d = np.array(diffs) * 100
print(f"{len(d)} simultaneous tag-vs-mask comparisons")
print(f"distance mask-centroid to tag-center: median {np.median(d):.1f} cm, "
      f"90th {np.percentile(d, 90):.1f} cm, max {d.max():.1f} cm")
print(f"within robot radius (<=10 cm): {(d <= 10).mean() * 100:.1f}%")
