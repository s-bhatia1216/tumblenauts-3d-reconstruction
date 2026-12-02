"""World-frame whole-robot tracks by crossing SAM2 mask rays between cameras.

The Nov 10 validation showed SAM2 masks give excellent direction (median 1.7
deg) but unusable width-based depth. With the flight rig solved and the
cameras audio-synced to milliseconds, each robot's mask centroid in each
camera is a precise world-frame ray; two cameras' rays crossed at the same
instant give the robot's 3D position with no depth-from-width at all.

Per parabola: load every camera's robots.csv (SAM2 output), map camera
time to the reference clock with the audio offsets, resample onto a common
10 Hz grid, and triangulate per robot in two tiers:

  trusted    the rod-pair crossing (blue_rod x pink_rod), unchanged from the
             rod-only pipeline: median 1.4 cm against tag truth.
  low_trust  where the rod pair cannot make a point, a least-squares fill-in
             from pairs that include at least one rod camera. Measured
             against rod-pair truth the polka-involved pairs carry 7-10 cm
             median error (solved polka poses are weak), matching the error
             model's low_trust tier; polka x polka pairs are 16-29 cm and
             are never used. pink_polka is dropped entirely in half2
             (~16 cm pose soft spot, tags 6/9 only).

Science consumers (drift, contact, accuracy checks) should keep tier ==
trusted; the safety-filter replay consumes both tiers with their e_pair.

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
CAMS = ("blue_rod", "pink_rod", "blue_polka", "pink_polka", "black_polka")
ROD = ("blue_rod", "pink_rod")
# pink_polka's half2 pose is a measured soft spot: solved on tags 6/9 only it
# validates at 21 cm median against rod-pair truth; re-resected on tags 6/8/9
# it improves to 13 cm — still above the 10 cm bar the other polka cameras
# clear (experiments/vej02_pink_polka.py), so it stays out of half2.
EXCLUDE = {"half2": {"pink_polka"}}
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


def solve_point(rays):
    """Least-squares point minimizing squared distance to every ray (p, d)."""
    M = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in rays:
        Pr = np.eye(3) - np.outer(d, d)
        M += Pr
        b += Pr @ p
    return np.linalg.solve(M, b)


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
            if cam in EXCLUDE.get(half, ()):
                continue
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
            pts = {"trusted": 0, "low_trust": 0}
            gaps = []
            for t in np.arange(t0, t1, GRID_DT):
                rays = {}
                for cam in obs:
                    if robot in obs[cam]:
                        px = nearest(obs[cam][robot], t)
                        if px is not None:
                            rays[cam] = make_ray(K, D, *rig_cams[half][cam], px)
                if len(rays) < 2:
                    continue
                point = None
                # trusted: the rod-pair crossing, exactly the legacy path
                if all(c in rays for c in ROD):
                    w, gap, st = cross_rays(*rays[ROD[0]], *rays[ROD[1]])
                    if gap <= args.max_gap and 0.3 < st[0] < 8 and 0.3 < st[1] < 8:
                        point, med_gap, used, tier = w, gap, 2, "trusted"
                if point is None:
                    # low-trust fill-in: pairs with at least one rod camera
                    inliers, pair_gaps = set(), []
                    cams_here = sorted(rays)
                    for a in range(len(cams_here)):
                        for b in range(a + 1, len(cams_here)):
                            ca, cb = cams_here[a], cams_here[b]
                            if ca not in ROD and cb not in ROD:
                                continue
                            _, gap, st = cross_rays(*rays[ca], *rays[cb])
                            if gap <= args.max_gap and 0.3 < st[0] < 8 and 0.3 < st[1] < 8:
                                inliers |= {ca, cb}
                                pair_gaps.append(gap)
                    if not inliers:
                        continue
                    point = solve_point([rays[c] for c in inliers])
                    med_gap = float(np.median(pair_gaps))
                    used, tier = len(inliers), "low_trust"
                rows.append([n, round(t, 2), robot, *np.round(point, 4),
                             round(med_gap, 4), used, tier])
                pts[tier] += 1
                if tier == "trusted":
                    gaps.append(med_gap)
            if pts["trusted"] or pts["low_trust"]:
                stats[robot] = (pts["trusted"], pts["low_trust"],
                                float(np.median(gaps)) if gaps else float("nan"))
        path = out_dir / f"p{n:02d}.csv"
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["parabola", "t_ref_s", "robot", "x_m", "y_m", "z_m",
                        "ray_gap_m", "n_cams", "tier"])
            w.writerows(rows)
        span = t1 - t0
        desc = ", ".join(f"{r}: {tr}+{lt} pts (gap {g*100:.1f} cm)"
                         for r, (tr, lt, g) in stats.items())
        print(f"p{n:02d} [{span:.0f} s window]: {desc if desc else 'no 2-camera points'}")
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
