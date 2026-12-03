"""Can relabeling recover the p14/p15 lost ticks? Verdict: no — and here is why.

triangulate_robots.py reports ~100–160 ticks per robot in p14/p15 where two
cameras both saw the robot but no camera pair passed the crossing gate. The
suspicion was SAM2 identity swaps. This experiment tests that two ways:

  swap scan      at every failed tick, cross robot X's ray in camera A with
                 every other robot Y's ray in camera B; a (A, X, B, Y) combo
                 that passes the gate on many ticks is a swap hypothesis.
  adjudication   where the two agreeing reference cameras (black_polka x
                 pink_polka) triangulate a same-label point, ask which of
                 blue_polka's labels passes closest — a rod-free identity vote.

Findings (2026-12-02, frame evidence in out/vej02_p15_bluepolka_cluster.jpg):

  p14  no swap hypothesis reaches 20 ticks. The failed ticks are polka-only
       moments whose pair gaps sit 6–33 cm above the gate — honest geometry
       (the pipeline never trusts polka x polka anyway), not mislabeling.
  p15  blue_polka's Frozen and Sunset labels flip INTERMITTENTLY (the
       adjudication votes alternate within 5 s bins) while a crew member
       handles clustered robots on the mat — visible in the saved frame.
       No wholesale relabel is supported; per-tick relabeling would rest on
       blue_polka's own 86 cm p95 error class, i.e. on the least trustworthy
       instrument. The gates correctly rejected these ticks.
  p15  Mermaid's failures miss by 10–54 cm across many camera pairs — mask
       quality during the same clustered period, not identity.

Conclusion: the lost ticks are not recoverable by relabeling; recovery would
need re-segmentation with human-verified identities. The acceptance gates did
their job.

Writes experiments/out/vej02_mask_identity.json.

Usage:
    python experiments/vej02_mask_identity.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
from triangulate_robots import (CAMS, cross_rays, load_obs, load_rig,  # noqa: E402
                                make_ray, nearest)

REF = ("black_polka", "pink_polka")
SUSPECT = "blue_polka"
GATE = 0.05


def gate_ok(gap, st):
    return gap <= GATE and 0.3 < st[0] < 8 and 0.3 < st[1] < 8


def main():
    K, D, rig_cams = load_rig(ROOT / "rigs/vej02_rig_solution.json")
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    sync = json.loads((ROOT / "output/flight_sync/sync.json").read_text())
    out = {}
    for pn in (14, 15):
        para = next(p for p in table["parabolas"] if p["parabola"] == pn)
        half = para["half"]
        offsets = sync["halves"][half]["offsets_s"]
        obs = {}
        for cam in CAMS:
            o = load_obs(para, cam, offsets[cam]["offset"], "output/vej02_dense")
            if o is not None:
                obs[cam] = o
        robots = sorted(set().union(*[set(o) for o in obs.values()]))
        t0, t1 = para["ref_start_s"] - 5, para["ref_end_s"] + 5
        own_fail = defaultdict(list)
        swap_hits = defaultdict(int)
        swap_tot = defaultdict(int)
        for robot in robots:
            for t in np.arange(t0, t1, 0.1):
                rays = {}
                for cam in obs:
                    if robot in obs[cam]:
                        px = nearest(obs[cam][robot], t)
                        if px is not None:
                            rays[cam] = make_ray(K, D, *rig_cams[half][cam], px)
                if len(rays) < 2:
                    continue
                cams_here = sorted(rays)
                gaps_here = {}
                ok = False
                for i in range(len(cams_here)):
                    for j in range(i + 1, len(cams_here)):
                        ca, cb = cams_here[i], cams_here[j]
                        _, gap, st = cross_rays(*rays[ca], *rays[cb])
                        gaps_here[(ca, cb)] = gap
                        ok = ok or gate_ok(gap, st)
                if ok:
                    continue
                for k, g in gaps_here.items():
                    own_fail[(robot, *k)].append(g)
                for (ca, cb), g in gaps_here.items():
                    for other in robots:
                        if other == robot or other not in obs.get(cb, {}):
                            continue
                        px2 = nearest(obs[cb][other], t)
                        if px2 is None:
                            continue
                        r2 = make_ray(K, D, *rig_cams[half][cb], px2)
                        _, gap2, st2 = cross_rays(*rays[ca], *r2)
                        swap_tot[(ca, robot, cb, other)] += 1
                        if gate_ok(gap2, st2):
                            swap_hits[(ca, robot, cb, other)] += 1
        # adjudication of the suspect camera's labels against the ref pair
        votes = defaultdict(lambda: defaultdict(int))
        for ref_robot in robots:
            for t in np.arange(t0, t1, 0.1):
                rr = {}
                for cam in REF:
                    if ref_robot in obs.get(cam, {}):
                        px = nearest(obs[cam][ref_robot], t)
                        if px is not None:
                            rr[cam] = make_ray(K, D, *rig_cams[half][cam], px)
                if len(rr) < 2:
                    continue
                w, gap, st = cross_rays(*rr[REF[0]], *rr[REF[1]])
                if not gate_ok(gap, st):
                    continue
                dists = {}
                for lbl in obs.get(SUSPECT, {}):
                    px2 = nearest(obs[SUSPECT][lbl], t)
                    if px2 is None:
                        continue
                    o2, d2 = make_ray(K, D, *rig_cams[half][SUSPECT], px2)
                    v = w - o2
                    dists[lbl] = float(np.linalg.norm(v - (v @ d2) * d2))
                if dists:
                    best = min(dists, key=dists.get)
                    if dists[best] < 0.30:
                        votes[ref_robot][best] += 1
        entry = {
            "failed_pair_gaps_cm": {
                f"{r.split(' ')[0]}:{ca}x{cb}": {
                    "n": len(g), "median_cm": round(100 * float(np.median(g)), 1)}
                for (r, ca, cb), g in sorted(own_fail.items()) if len(g) >= 20},
            "swap_hypotheses_20plus": {
                f"{x.split(' ')[0]}@{ca} ~ {y.split(' ')[0]}@{cb}":
                f"{swap_hits[k]}/{swap_tot[k]}"
                for k in sorted(swap_hits, key=lambda k: -swap_hits[k])
                if swap_hits[k] >= 20
                for ca, x, cb, y in [k]},
            "suspect_label_votes": {
                r.split(" ")[0]: {l.split(" ")[0]: c for l, c in sorted(v.items())}
                for r, v in votes.items()},
        }
        out[f"p{pn:02d}"] = entry
        print(f"p{pn:02d}: {len(entry['swap_hypotheses_20plus'])} swap hypotheses, "
              f"votes: {entry['suspect_label_votes']}")
    out["verdict"] = (
        "No recoverable swaps. p14 failures are polka-only geometry. p15 shows "
        "intermittent Frozen<->Sunset flips in blue_polka during crew handling "
        "of clustered robots (see out/vej02_p15_bluepolka_cluster.jpg); no "
        "wholesale relabel is supported and the crossing gates correctly "
        "rejected the affected ticks.")
    path = ROOT / "experiments/out/vej02_mask_identity.json"
    path.write_text(json.dumps(out, indent=1))
    print("verdict:", out["verdict"])
    print(f"-> {path}")


if __name__ == "__main__":
    main()
