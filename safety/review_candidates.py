"""Render the audit's candidate-contact moments as annotated frames for review.

The collision audit can EXCLUDE contact and can flag CANDIDATE time (both
robots in view, contact not excluded) — but deciding whether a sighted close
approach was an actual contact is a job for eyes on the footage. This script
picks, per reviewed pair, the most contact-like visible tick:

  stereo pairs     the co-fix tick with minimum observed separation
  mono-only pairs  the tick minimizing the raw tube-tube distance (before
                   error radii), i.e. where the geometry looks closest

then extracts a frame from up to two cameras that saw both robots at that
tick (rod cameras preferred), circles both mask centroids, and writes
safety/out_flight_replay/candidate_review/<pNN>_<pair>_<cam>.jpg plus
review.json holding the metadata and a verdict field per moment (filled in
by the human or agent doing the review).

Pairs reviewed: every pair with a stereo minimum <= --stereo-below (default
0.30 m), plus the --mono-top (default 4) never-stereo pairs with the most
candidate time.

Usage:
    python safety/review_candidates.py
    python safety/review_candidates.py --raw-root /path/to/DJICameras_RawVideos
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "safety"))
sys.path.insert(0, str(ROOT / "reconstruction"))
from common import Bounds  # noqa: E402
from collision_audit import (clip_ray, flight_volume_box, load_tracks,  # noqa: E402
                             seg_seg_dist)
from triangulate_robots import CAMS, ROD, load_obs, load_rig, make_ray, nearest  # noqa: E402

FOLDER = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
          "pink_polka": "PinkPolka", "black_polka": "BlackPolka"}
COLORS = ["#00c8ff", "#ffa000"]
DT = 0.1


def frame_at(video, t, out_png):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}",
                    "-i", str(video), "-frames:v", "1", str(out_png)], check=True)


def annotate(png, marks, caption):
    im = Image.open(png)
    dr = ImageDraw.Draw(im)
    for (x, y, label), col in zip(marks, COLORS):
        dr.ellipse([x - 34, y - 34, x + 34, y + 34], outline=col, width=7)
        dr.text((x + 40, y - 24), label, fill=col)
    dr.rectangle([0, im.height - 64, im.width, im.height], fill="#101418")
    dr.text((24, im.height - 48), caption, fill="#ffffff")
    im.resize((im.width // 2, im.height // 2)).convert("RGB").save(png, quality=82)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-root",
                    default="/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
    ap.add_argument("--stereo-below", type=float, default=0.30)
    ap.add_argument("--mono-top", type=int, default=4)
    args = ap.parse_args()
    raw_root = Path(args.raw_root)

    b = Bounds.from_error_model(str(ROOT / "tracks/error_model.json"))
    audit = json.loads((ROOT / "safety/out_flight_replay/collision_audit.json").read_text())
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    K, D, rig_cams = load_rig(ROOT / "rigs/vej02_rig_solution.json")
    lo, hi = flight_volume_box()
    out_dir = ROOT / "safety/out_flight_replay/candidate_review"
    out_dir.mkdir(exist_ok=True)

    # choose the moments
    stereo_sel, mono_pool = [], []
    for n, e in audit["parabolas"].items():
        for pk, p in e["pairs"].items():
            if p["min_seen_m"] is not None and p["min_seen_m"] <= args.stereo_below:
                stereo_sel.append((int(n), pk, p["min_seen_m"]))
            elif p["min_seen_m"] is None and p["candidate_s"] > 0:
                mono_pool.append((int(n), pk, p["candidate_s"]))
    mono_pool.sort(key=lambda x: -x[2])
    chosen = [(n, pk, "stereo") for n, pk, _ in sorted(stereo_sel, key=lambda x: x[2])]
    chosen += [(n, pk, "mono") for n, pk, _ in mono_pool[:args.mono_top]]

    review = []
    for n, pk, kind in chosen:
        para = next(p for p in table["parabolas"] if p["parabola"] == n)
        half = para["half"]
        offsets = sync["halves"][half]["offsets_s"]
        ra, rb = [s.strip() for s in pk.split("|")]
        tracks = load_tracks(n, b)
        obs = {}
        for cam in CAMS:
            o = load_obs(para, cam, offsets[cam]["offset"], "output/vej02_dense")
            if o is not None:
                obs[cam] = o
        t0, t1 = para["ref_start_s"], para["ref_end_s"]
        k0, k1 = round(t0 * 10), round(t1 * 10)
        best = None   # (metric, tick)
        if kind == "stereo":
            fa, fb = tracks.get(ra, {}), tracks.get(rb, {})
            for k in set(fa) & set(fb):
                if not (k0 <= k <= k1):
                    continue
                d = float(np.linalg.norm(fa[k][0] - fb[k][0]))
                if best is None or d < best[0]:
                    best = (d, k)
        else:
            for k in range(k0, k1 + 1):
                t = k * DT
                segs = {}
                for r in (ra, rb):
                    ss = []
                    for cam in obs:
                        if r in obs[cam]:
                            px = nearest(obs[cam][r], t)
                            if px is not None:
                                o2, d2 = make_ray(K, D, *rig_cams[half][cam], px)
                                sr = clip_ray(o2, d2, lo, hi)
                                if sr is not None:
                                    ss.append((o2 + sr[0] * d2, o2 + sr[1] * d2))
                    segs[r] = ss
                if not segs[ra] or not segs[rb]:
                    continue
                dd = max(min(seg_seg_dist(p1, q1, p2, q2) for p2, q2 in segs[rb])
                         for p1, q1 in segs[ra])
                if best is None or dd < best[0]:
                    best = (dd, k)
        if best is None:
            continue
        metric, k = best
        t_ref = k * DT
        cams_both = [c for c in CAMS if c in obs
                     and ra in obs[c] and rb in obs[c]
                     and nearest(obs[c][ra], t_ref) is not None
                     and nearest(obs[c][rb], t_ref) is not None]
        cams_both.sort(key=lambda c: (c not in ROD, c))
        frames = []
        for cam in cams_both[:2]:
            video = raw_root / FOLDER[cam] / para["cameras"][cam]["file"]
            if not video.exists():
                print(f"  !! missing video {video}")
                continue
            t_raw = t_ref - offsets[cam]["offset"]
            name = f"p{n:02d}_{ra.split(' ')[0]}-{rb.split(' ')[0]}_{cam}.jpg"
            png = out_dir / name
            frame_at(video, t_raw, png)
            marks = []
            for r in (ra, rb):
                cx, cy = nearest(obs[cam][r], t_ref)
                marks.append((cx, cy, r.split(" ")[0]))
            cap = (f"p{n:02d}  {ra.split(' ')[0]}-{rb.split(' ')[0]}  t_ref={t_ref:.1f}s  "
                   f"{cam}  " + (f"observed 3D sep {metric:.3f} m"
                                 if kind == "stereo" else
                                 f"tightest mono geometry {metric:.3f} m"))
            annotate(png, marks, cap)
            frames.append(name)
            print(f"p{n:02d} {ra.split(' ')[0]}-{rb.split(' ')[0]} t={t_ref:.1f} "
                  f"{kind} {metric:.3f} m -> {name}")
        review.append({"parabola": n, "pair": pk, "kind": kind,
                       "t_ref_s": round(t_ref, 1),
                       "metric_m": round(metric, 3), "frames": frames,
                       "verdict": ""})
    (out_dir / "review.json").write_text(json.dumps(review, indent=1))
    print(f"-> {out_dir}/review.json  ({len(review)} moments)")


if __name__ == "__main__":
    main()
