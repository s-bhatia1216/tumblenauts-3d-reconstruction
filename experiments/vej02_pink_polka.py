"""Can pink_polka rejoin half2? Re-resect its pose on a third tag and validate.

The shipped rig solves pink_polka's half2 pose from anchor tags 6 and 9 only
(the 20-frame sighting cut drops tag 8 at 8 sightings), leaving a depth soft
spot: its half2 position sits 16 cm from half1's, and triangulate_robots.py
excludes the camera in half2 outright.

This experiment is deliberately scoped so nothing shipped moves: the lens,
every tag pose and every other camera stay EXACTLY as in
rigs/vej02_rig_solution.json. Only pink_polka/half2 is re-resected (solvePnP
on the median corners of tags 6, 8, 9 — 8 sightings of a static tag give a
clean median), then validated the same way the 7-10 cm polka numbers in
triangulate_robots.py were made: cross pink_polka with each rod camera at
instants where the rod-pair (trusted) point exists, and measure the distance
to that trusted point, across every half2 parabola.

Verdict (vision-only coverage plan, 2026-12-02): the camera rejoins half2 not
by pretending to clear the generic low_trust bar, but with its OWN measured
error class (tracks/pair_error_model.json) — so --patch installs the
re-resected pose whenever it validates strictly better than the shipped one,
and the per-pair error model carries its true error downstream.

Writes experiments/out/vej02_pink_polka.json; with --patch, also rewrites the
pink_polka half2 entry of rigs/vej02_rig_solution.json in place.

Usage:
    python experiments/vej02_pink_polka.py          # evaluate only
    python experiments/vej02_pink_polka.py --patch  # evaluate + patch the rig
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
from rig_bundle import tag_obj  # noqa: E402
from triangulate_robots import cross_rays, load_obs, load_rig, make_ray, nearest  # noqa: E402

RIG = ROOT / "rigs/vej02_rig_solution.json"
ANCHORS = ROOT / "output/flight_anchors"
CAM = "pink_polka"
HALF = "half2"
MIN_FRAMES = 5     # tag 8 has 8 sightings; the scene is static, the median is clean
TAG_SIZE = 0.182
ROD = ("blue_rod", "pink_rod")


def median_corners(min_frames):
    """{tag_id: median 4x2 px} for pink_polka's half2 anchor file."""
    files = sorted(ANCHORS.glob(f"{CAM}__*.json"))
    data = json.loads(files[1].read_text())   # files sort by timestamp: [half1, half2]
    assert data["camera"] == CAM
    per = defaultdict(list)
    for dets in data["frames"].values():
        for tid, det in dets.items():
            per[int(tid)].append(det["corners"])
    return {tid: np.median(np.float64(cs), axis=0) for tid, cs in per.items()
            if len(cs) >= min_frames}


def resect(rig, corners):
    """solvePnP of pink_polka half2 against the SHIPPED tag poses + lens."""
    f = rig["lens"]["f"]
    K = np.array([[f, 0, 1920], [0, f, 1080], [0, 0, 1.0]])
    D = np.array([rig["lens"]["k1"], rig["lens"]["k2"], 0, 0, 0.0])
    obj = tag_obj(TAG_SIZE)
    world, img = [], []
    for tid, px in sorted(corners.items()):
        t = rig["tags"][str(tid)]
        R_wt, c_wt = np.array(t["R"]), np.array(t["centre_w"])
        world.append((R_wt @ obj.T).T + c_wt)
        img.append(px)
    world, img = np.concatenate(world), np.concatenate(img)
    ok, rv, tv = cv2.solvePnP(world, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
    assert ok
    rv, tv = cv2.solvePnPRefineLM(world, img, K, D, rv, tv)
    R_cw, t_cw = cv2.Rodrigues(rv)[0], tv.ravel()
    proj, _ = cv2.projectPoints(world, rv, tv.reshape(3, 1), K, D)
    resid = float(np.abs(proj.reshape(-1, 2) - img).mean())
    return R_cw, t_cw, resid


def validate(pose, label):
    """Median |pink_polka x rod crossing - trusted rod-pair point| over half2."""
    K, D, rig_cams = load_rig(RIG)
    cams = dict(rig_cams[HALF])
    cams[CAM] = pose
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    errs, per_para = [], {}
    for para in table["parabolas"]:
        if para["half"] != HALF:
            continue
        offsets = sync["halves"][HALF]["offsets_s"]
        obs = {}
        for cam in (*ROD, CAM):
            o = load_obs(para, cam, offsets[cam]["offset"], "output/vej02_dense")
            if o is not None:
                obs[cam] = o
        if len(obs) < 3:
            continue
        here = []
        robots = sorted(set(obs[ROD[0]]) & set(obs[ROD[1]]) & set(obs[CAM]))
        for robot in robots:
            for t in np.arange(para["ref_start_s"] - 5, para["ref_end_s"] + 5, 0.1):
                px = {c: nearest(obs[c][robot], t) for c in obs if robot in obs[c]}
                if any(px.get(c) is None for c in (*ROD, CAM)):
                    continue
                rays = {c: make_ray(K, D, *cams[c], p) for c, p in px.items()}
                w, gap, st = cross_rays(*rays[ROD[0]], *rays[ROD[1]])
                if gap > 0.05 or not (0.3 < st[0] < 8 and 0.3 < st[1] < 8):
                    continue
                for rod in ROD:
                    q, gap2, st2 = cross_rays(*rays[CAM], *rays[rod])
                    if 0.3 < st2[0] < 8 and 0.3 < st2[1] < 8:
                        here.append(float(np.linalg.norm(q - w)))
        if here:
            per_para[para["parabola"]] = (len(here), float(np.median(here)))
            errs.extend(here)
    med = float(np.median(errs)) if errs else float("nan")
    p90 = float(np.percentile(errs, 90)) if errs else float("nan")
    print(f"{label:28s} n={len(errs):5d}  median {100*med:5.1f} cm  p90 {100*p90:5.1f} cm  "
          + " ".join(f"p{k:02d}:{100*v[1]:.0f}cm" for k, v in sorted(per_para.items())))
    return {"n": len(errs), "median_m": round(med, 4), "p90_m": round(p90, 4),
            "per_parabola_median_m": {k: round(v[1], 4) for k, v in sorted(per_para.items())}}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--patch", action="store_true",
                    help="write the re-resected pose into rigs/vej02_rig_solution.json")
    args = ap.parse_args()

    rig = json.loads(RIG.read_text())
    shipped = rig["halves"][HALF]["cameras"][CAM]
    p1 = np.array(rig["halves"]["half1"]["cameras"][CAM]["position_w"])
    corners = median_corners(MIN_FRAMES)
    print(f"half2 {CAM} anchor tags at >= {MIN_FRAMES} sightings: {sorted(corners)}")

    R_cw, t_cw, resid = resect(rig, corners)
    pos = -R_cw.T @ t_cw
    print(f"shipped pose  (tags {shipped['tags_used']}): {shipped['position_w']}  "
          f"resid {shipped['mean_resid_px']} px,  {np.linalg.norm(np.array(shipped['position_w']) - p1)*100:.1f} cm from half1")
    print(f"re-resected   (tags {sorted(corners)}): {pos.round(4).tolist()}  "
          f"resid {resid:.2f} px,  {np.linalg.norm(pos - p1)*100:.1f} cm from half1")

    shipped_pose = (np.array(shipped["R"]), np.array(shipped["t"]))
    results = {
        "tags_used": sorted(corners),
        "shipped": {"position_w": shipped["position_w"],
                    "validation": validate(shipped_pose, "shipped 2-tag pose")},
        "resected": {"position_w": pos.round(4).tolist(), "mean_resid_px": round(resid, 2),
                     "offset_from_half1_m": round(float(np.linalg.norm(pos - p1)), 4),
                     "validation": validate((R_cw, t_cw), "re-resected 3-tag pose")},
    }
    good = (results["resected"]["validation"]["median_m"]
            < results["shipped"]["validation"]["median_m"])
    results["verdict"] = ("patch: re-resected pose validates strictly better; the camera "
                          "rejoins half2 under its own measured error class" if good else
                          "keep the shipped pose: re-resection did not improve validation")
    print("verdict:", results["verdict"])

    out = ROOT / "experiments/out"
    out.mkdir(exist_ok=True)
    (out / "vej02_pink_polka.json").write_text(json.dumps(results, indent=2))

    if args.patch:
        if not good:
            print("NOT patching (verdict failed)")
            return
        rig["halves"][HALF]["cameras"][CAM] = {
            "R": R_cw.tolist(), "t": t_cw.tolist(),
            "position_w": pos.round(4).tolist(),
            "mean_resid_px": round(resid, 2),
            "tags_used": sorted(corners),
            "note": f"re-resected on shipped lens+tags (experiments/vej02_pink_polka.py, "
                    f"min {MIN_FRAMES} sightings); every other entry untouched",
        }
        RIG.write_text(json.dumps(rig, indent=2))
        print(f"patched {RIG} (pink_polka half2 only)")


if __name__ == "__main__":
    main()
