"""World-frame whole-robot tracks by crossing SAM2 mask rays between cameras.

The Nov 10 validation showed SAM2 masks give excellent direction (median 1.7
deg) but unusable width-based depth. With the flight rig solved and the
cameras audio-synced to milliseconds, each robot's mask centroid in each
camera is a precise world-frame ray; two cameras' rays crossed at the same
instant give the robot's 3D position with no depth-from-width at all.

Per parabola: load each rod camera's robots.csv (SAM2 output), map camera
time to the reference clock with the audio offsets, resample onto a common
10 Hz grid, triangulate per robot, and keep points where the two rays pass
within --max-gap of each other.

Outputs tracks/vej02_tracks/p<NN>.csv and a summary to stdout.

Usage:
    python tracks/triangulate_robots.py            # all parabolas found on disk
    python tracks/triangulate_robots.py --parabola 3
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
CAMS = ("blue_rod", "pink_rod")
GRID_DT = 0.1          # s, output rate
MATCH_TOL = 0.075      # s, max distance from grid time to an observation


def load_rig(path):
    rig = json.loads(Path(path).read_text())
    f = rig["lens"]["f"]
    K = np.array([[f, 0, 1920], [0, f, 1080], [0, 0, 1.0]])
    D = np.array([rig["lens"]["k1"], rig["lens"]["k2"], 0, 0, 0.0])
    cams = {h: {c: (np.array(e["R"]), np.array(e["t"]))
                for c, e in half["cameras"].items()}
            for h, half in rig["halves"].items()}
    return K, D, cams


def make_ray(K, D, R_cw, t_cw, px):
    und = cv2.undistortPoints(np.float64(px).reshape(1, 1, 2), K, D).reshape(2)
    d = np.array([und[0], und[1], 1.0])
    d /= np.linalg.norm(d)
    return -R_cw.T @ t_cw, R_cw.T @ d


def cross_rays(p1, d1, p2, d2):
    A = np.stack([d1, -d2], axis=1)
    st, *_ = np.linalg.lstsq(A, p2 - p1, rcond=None)
    q1, q2 = p1 + st[0] * d1, p2 + st[1] * d2
    return (q1 + q2) / 2, float(np.linalg.norm(q1 - q2)), st


def load_obs(para, cam, offset, obs_root):
    """[(t_ref, (cx, cy)), ...] per robot for one camera's window."""
    stem = Path(para["cameras"][cam]["file"]).stem
    path = REPO / obs_root / f"p{para['parabola']:02d}_{cam}" / stem / "robots.csv"
    if not path.exists():
        return None
    out = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            out[r["robot"]].append((float(r["time_s"]) + offset,
                                    (float(r["cx"]), float(r["cy"]))))
    return out


def nearest(series, t):
    i = np.searchsorted([s[0] for s in series], t)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(series):
            dt = abs(series[j][0] - t)
            if dt <= MATCH_TOL and (best is None or dt < best[0]):
                best = (dt, series[j][1])
    return best[1] if best else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rig", default="rigs/vej02_rig_solution.json")
    ap.add_argument("--parabolas", default="rigs/vej02_parabolas.json")
    ap.add_argument("--sync", default="output/flight_sync/sync.json")
    ap.add_argument("--parabola", type=int, help="only this parabola number")
    ap.add_argument("--max-gap", type=float, default=0.05,
                    help="max ray-to-ray distance, m (true crossings sit under ~4 cm; "
                         "coast-drifted masks produce a 6-30 cm tail)")
    ap.add_argument("--obs-root", default="output/vej02_para",
                    help="root of per-window robots.csv trees")
    ap.add_argument("--out", default="tracks/vej02_tracks")
    args = ap.parse_args()

    K, D, rig_cams = load_rig(REPO / args.rig)
    table = json.loads((REPO / args.parabolas).read_text())
    sync = json.loads((REPO / args.sync).read_text())
    out_dir = REPO / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    for para in table["parabolas"]:
        n = para["parabola"]
        if args.parabola is not None and n != args.parabola:
            continue
        half = para["half"]
        offsets = sync["halves"][half]["offsets_s"]
        obs = {}
        for cam in CAMS:
            o = load_obs(para, cam, offsets[cam]["offset"], args.obs_root)
            if o is not None:
                obs[cam] = o
        if len(obs) < 2:
            print(f"p{n:02d}: segmentation not ready ({sorted(obs)})")
            continue
        robots = sorted(set().union(*[set(o) for o in obs.values()]))
        rows, stats = [], {}
        t0, t1 = para["ref_start_s"] - 5, para["ref_end_s"] + 5
        for robot in robots:
            pts = 0
            gaps = []
            for t in np.arange(t0, t1, GRID_DT):
                pxs = {}
                for cam in CAMS:
                    if robot in obs.get(cam, {}):
                        px = nearest(obs[cam][robot], t)
                        if px is not None:
                            pxs[cam] = px
                if len(pxs) < 2:
                    continue
                (c1, c2) = CAMS
                p1, d1 = make_ray(K, D, *rig_cams[half][c1], pxs[c1])
                p2, d2 = make_ray(K, D, *rig_cams[half][c2], pxs[c2])
                w, gap, st = cross_rays(p1, d1, p2, d2)
                if gap > args.max_gap or not (0.3 < st[0] < 8 and 0.3 < st[1] < 8):
                    continue
                rows.append([n, round(t, 2), robot, *np.round(w, 4), round(gap, 4)])
                pts += 1
                gaps.append(gap)
            if pts:
                stats[robot] = (pts, float(np.median(gaps)))
        path = out_dir / f"p{n:02d}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["parabola", "t_ref_s", "robot", "x_m", "y_m", "z_m", "ray_gap_m"])
            w.writerows(rows)
        span = t1 - t0
        desc = ", ".join(f"{r}: {p} pts (gap {g*100:.1f} cm)" for r, (p, g) in stats.items())
        print(f"p{n:02d} [{span:.0f} s window]: {desc if desc else 'no 2-camera points'}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
