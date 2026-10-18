"""Build the tracking-error model and failure-set parameters from the synced footage.

Two camera tiers, decided by cross-camera agreement (tracks/relative_tracks.py):
  trusted    cameras whose robot-robot distances agree with each other
  low_trust  cameras that agree worse (robots near the strongly distorted
             frame edges); used to fill gaps with a looser bound

For each tier this measures the per-camera error of robot-robot distances
(trusted: pairwise disagreement / sqrt(2); low-trust: difference from the
trusted consensus), keeps the raw error samples for the simulator's sensor
model, and records blind spots for "seen by a trusted camera" and "seen by
any camera". It then fixes the failure-set parameters:

    d_min        = enclosure diameter + impact clearance
    e_pair[tier] = 95th-percentile robot-robot distance error  (inflates d_min)

Usage:
    python tracks/error_model.py --session 2026-09-29 --trusted blue_floor blue_rod pink_rod \
        --low-trust black_floor pink_floor --focal 1270
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import relative_tracks as rt  # noqa: E402
from calibrate_from_tags import tag_object_points  # noqa: E402


def quantiles(x):
    a = np.abs(np.asarray(x))
    return {"n": int(len(a)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)),
            "rms": float(np.sqrt(np.mean(np.square(x))))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-09-29")
    ap.add_argument("--trusted", nargs="+", required=True)
    ap.add_argument("--low-trust", nargs="*", default=[])
    ap.add_argument("--focal", type=float, required=True, help="focal length chosen by the cross-camera sweep (px)")
    ap.add_argument("--calib", default="calib/osmo_action6_4k60_PROVISIONAL.json", help="source of k1, k2")
    ap.add_argument("--rig", default="rigs/2026-10-15_arena.json")
    ap.add_argument("--impact-clearance-m", type=float, default=0.02)
    ap.add_argument("--out", default="tracks/error_model.json")
    args = ap.parse_args()

    rig = json.loads(Path(args.rig).read_text())["robots"]
    k = json.loads(Path(args.calib).read_text())["dist_coeffs"][:2]
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}
    folder = lambda c: f"output/{args.session}_{c}"  # noqa: E731

    cams = args.trusted + args.low_trust
    data = rt.load([folder(c) for c in cams], "robots.json", 20, 1)
    dists = {c: rt.pair_distances(rt.robot_positions(data[c], args.focal, k, objp, offsets)) for c in cams}

    trusted_err, _ = rt.disagreement({c: dists[c] for c in args.trusted})
    consensus = {}
    for c in args.trusted:
        for key, v in dists[c].items():
            consensus.setdefault(key, []).append(v)
    consensus = {key: float(np.median(v)) for key, v in consensus.items()}
    low_err = [dists[c][key] - consensus[key] for c in args.low_trust for key in dists[c].keys() & consensus.keys()]

    def blind(cameras):
        import subprocess
        out = Path(f"motion/blind_spots_{args.session}_{'_'.join(sorted(cameras))}.json")
        if not out.exists():
            subprocess.run([sys.executable, "motion/blind_spots.py", *[folder(c) for c in cameras],
                            "--out", str(out)], check=True, capture_output=True)
        d = json.loads(out.read_text())
        return str(out), {r: {kk: v[kk] for kk in ("seen_fraction",)} | {"blind_spot_s": {kk: v["blind_spot_s"][kk]
                          for kk in ("median", "p90", "p99", "max")}} for r, v in d["robots"].items()}

    trusted_blind_file, trusted_blind = blind(args.trusted)
    any_blind_file, any_blind = blind(cams)

    e_trusted = quantiles(trusted_err)
    e_low = quantiles(low_err) if low_err else None
    d_contact = rig["enclosure_diameter_m"]
    model = {
        "session": args.session,
        "lens": {"f_px": args.focal, "k1": k[0], "k2": k[1], "cx": 1920, "cy": 1080,
                 "source": "focal from cross-camera agreement sweep; k1, k2 from the provisional board fit"},
        "tiers": {"trusted": args.trusted, "low_trust": args.low_trust},
        "pair_distance_error_m": {"trusted": e_trusted, "low_trust": e_low},
        "error_samples_m": {"trusted": [round(float(x), 4) for x in trusted_err],
                            "low_trust": [round(float(x), 4) for x in low_err]},
        "blind_spots": {"trusted_only": {"file": trusted_blind_file, "robots": trusted_blind},
                        "any_camera": {"file": any_blind_file, "robots": any_blind}},
        "failure_set": {
            "d_contact_m": d_contact,
            "impact_clearance_m": args.impact_clearance_m,
            "d_min_m": d_contact + args.impact_clearance_m,
            "e_pair_m": {"trusted": e_trusted["p95"], "low_trust": e_low["p95"] if e_low else None},
            "T_max_s": max(v["blind_spot_s"]["max"] for v in any_blind.values()),
            "notes": "e_pair is the 95th-percentile robot-robot distance error per camera tier; the filter "
                     "inflates d_min by e_pair of the tier that produced each estimate, plus v_max times "
                     "the time since each robot was last seen. T_max is the longest blind spot observed "
                     "with any camera; exceeding it is an ODD exit.",
        },
    }
    Path(args.out).write_text(json.dumps(model, indent=1))

    # Fused relative track: per frame and robot pair, the trusted-camera median
    # when available, otherwise the low-trust median, with its error bound.
    import csv
    fused_path = Path(f"tracks/{args.session}_pair_distances.csv")
    keys = set().union(*[d.keys() for d in dists.values()])
    with open(fused_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "robot_a", "robot_b", "distance_m", "tier", "n_cameras", "error_bound_p95_m"])
        for key in sorted(keys):
            tv = [dists[c][key] for c in args.trusted if key in dists[c]]
            lv = [dists[c][key] for c in args.low_trust if key in dists[c]]
            if tv:
                w.writerow([*key, round(float(np.median(tv)), 4), "trusted", len(tv), round(e_trusted["p95"], 3)])
            else:
                w.writerow([*key, round(float(np.median(lv)), 4), "low_trust", len(lv), round(e_low["p95"], 3)])
    print(f"wrote {fused_path}")
    f = model["failure_set"]
    print(f"lens f {args.focal:.0f}px; trusted {args.trusted}, low-trust {args.low_trust}")
    print(f"robot-robot distance error  trusted: median {e_trusted['median']:.3f}  p95 {e_trusted['p95']:.3f}  "
          f"p99 {e_trusted['p99']:.3f} m (n={e_trusted['n']})")
    if e_low:
        print(f"                           low-trust: median {e_low['median']:.3f}  p95 {e_low['p95']:.3f}  "
              f"p99 {e_low['p99']:.3f} m (n={e_low['n']})")
    print(f"failure set: d_min {f['d_min_m']:.3f} m, e_pair trusted {f['e_pair_m']['trusted']:.3f} m / "
          f"low-trust {f['e_pair_m']['low_trust']:.3f} m, T_max {f['T_max_s']:.2f} s")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
