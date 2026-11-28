"""Multi-camera calibration from robot AprilTags (bundle adjustment).

Jointly estimates, from tags seen by two or more cameras at the same instant:
  - one lens model shared by the identical cameras (f, k1, k2; principal point
    at the image centre),
  - each camera's pose in the arena frame,
  - each observed tag's 3D pose.
Metric scale comes from the measured tag sizes; the arena frame comes from the
tape-measured camera positions in the rig file (used as soft priors).

Validation: camera heights listed in --holdout-z are NOT used as priors, so the
recovered height can be compared with the tape measurement.

Usage:
    python bundle_adjust.py output/2026-10-15_synced_tags rigs/2026-10-15_arena.json \\
        --name 2026-10-15 --holdout-z pink_rod
Writes calib/<name>_multicam.json.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from calibrate_from_tags import tag_object_points

W, H = 3840, 2160
CX, CY = W / 2, H / 2


def load_observations(folder, robots_json, min_side):
    known = {t for tags in json.loads(Path(robots_json).read_text()).values() for t in tags}
    obs = defaultdict(dict)  # (instant, tag_key) -> {camera: corners(4,2)}
    for cam_dir in sorted(Path(folder).iterdir()):
        f = cam_dir / "detections.csv"
        if not f.exists():
            continue
        with open(f) as fh:
            for r in csv.DictReader(fh):
                key = f"{r['family']}:{r['tag_id']}"
                if key in known and float(r["side_px"]) >= min_side:
                    obs[(int(r["instant"]), key)][cam_dir.name] = np.float64(json.loads(r["corners"]))
    return {k: v for k, v in obs.items() if len(v) >= 2}


def project(points_w, rvec, tvec, intr):
    """points_w (N,3) -> pixels (N,2) with shared radial model."""
    f, k1, k2 = intr
    R, _ = cv2.Rodrigues(rvec)
    pc = points_w @ R.T + tvec
    z = pc[:, 2:3]
    xy = pc[:, :2] / np.maximum(z, 1e-3)  # smooth guard for points behind the camera
    r2 = np.sum(xy ** 2, 1, keepdims=True)
    xy = xy * (1 + k1 * r2 + k2 * r2 ** 2)
    return np.c_[f * xy[:, 0] + CX, f * xy[:, 1] + CY], z[:, 0]


def pose_inv(R, t):
    return R.T, -R.T @ t


def init_poses(obs, objp, cams, f0, dist0=None):
    """Camera poses (relative to the first camera) from per-tag PnP, then tag poses."""
    K = np.array([[f0, 0, CX], [0, f0, CY], [0, 0, 1]])
    D = None if dist0 is None else np.array([dist0[0], dist0[1], 0, 0, 0], float)
    pnp = {}  # (obs_key, cam) -> (R, t) tag->camera
    for key, views in obs.items():
        o = objp[key[1].split(":")[0]]
        for cam, c in views.items():
            ok, rv, tv = cv2.solvePnP(o, c, K, D, flags=cv2.SOLVEPNP_IPPE)
            if ok:
                pnp[(key, cam)] = (cv2.Rodrigues(rv)[0], tv.ravel())
    # relative pose cam_b -> cam_a candidates, pick the consensus (most inliers)
    def relative(a, b):
        cands = []
        for key, views in obs.items():
            if a in views and b in views and (key, a) in pnp and (key, b) in pnp:
                Ra, ta = pnp[(key, a)]
                Rb, tb = pnp[(key, b)]
                Rbi, tbi = pose_inv(Rb, tb)
                cands.append((Ra @ Rbi, Ra @ tbi + ta))  # X_a = R X_b + t
        if len(cands) < 5:
            return None, 0
        Rs = np.array([c[0] for c in cands])
        ts = np.array([c[1] for c in cands])
        best, best_n = None, -1
        for i in range(0, len(cands), max(1, len(cands) // 300)):
            cosang = (np.einsum("ij,nij->n", Rs[i], Rs) - 1) / 2  # trace(Ri^T Rn)
            n = int(np.sum((cosang > np.cos(np.radians(8))) & (np.linalg.norm(ts - ts[i], axis=1) < 0.25)))
            if n > best_n:
                best, best_n = (Rs[i], ts[i]), n
        return best, best_n
    ref = cams[0]
    poses = {ref: (np.eye(3), np.zeros(3))}  # world(=ref cam) -> cam
    while len(poses) < len(cams):
        best = None
        for a in list(poses):
            for b in cams:
                if b in poses:
                    continue
                rel, n = relative(a, b)
                if rel is not None and (best is None or n > best[2]):
                    best = (a, b, n, rel)
        if best is None:
            raise SystemExit(f"cameras {set(cams) - set(poses)} share no tag views with the others")
        a, b, n, (Rab, tab) = best  # X_a = Rab X_b + tab
        Ra, ta = poses[a]
        Rbi, tbi = pose_inv(Rab, tab)  # X_b = Rbi X_a + tbi
        poses[b] = (Rbi @ Ra, Rbi @ ta + tbi)
        print(f"   init {b} from {a} ({n} agreeing tag views)")
    return poses, pnp


def umeyama(src, dst):
    """Similarity transform dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = np.trace(np.diag(sig) @ E) / S.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def rot_up_to(up_c):
    """A world->camera rotation R with R @ [0,0,1] = up_c (world z up)."""
    z = up_c / np.linalg.norm(up_c)
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = a - z * (a @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.c_[x, y, z]  # columns = images of world x, y, z


def rz(psi):
    c, s_ = np.cos(psi), np.sin(psi)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])


def geometric_init(folder, robots_json, cams, centres_w, objp, f0, k0, min_side):
    """Camera rotations from gravity (side-tag up axes) plus a 1-D heading search.

    Camera positions come from the tape-measured rig. Pitch and roll come from
    the averaged in-plane 'up' axis of side tags on the hanging robots. Each
    camera's remaining heading is chosen so that the robot positions it sees
    (from metric tag PnP) agree with the other cameras at the same instants.
    """
    t2r = {t: r for r, tags in json.loads(Path(robots_json).read_text()).items() for t in tags}
    K = np.array([[f0, 0, CX], [0, f0, CY], [0, 0, 1]])
    D = np.array([k0[0], k0[1], 0, 0, 0], float)
    ups, robot_pts, tag_pose = {}, {}, {}
    for c in cams:
        ys, pts = [], defaultdict(list)
        with open(Path(folder) / c / "detections.csv") as fh:
            for r in csv.DictReader(fh):
                key = f"{r['family']}:{r['tag_id']}"
                if key not in t2r or float(r["side_px"]) < min_side:
                    continue
                fam = r["family"]
                corners = np.float64(json.loads(r["corners"]))
                ok, rv, tv = cv2.solvePnP(objp[fam], corners, K, D, flags=cv2.SOLVEPNP_IPPE)
                if not ok:
                    continue
                R, t = cv2.Rodrigues(rv)[0], tv.ravel()
                tag_pose[(int(r["instant"]), key, c)] = (R, t)
                if fam == "tag16h5":
                    # 2D "up" of the tag in the image: bottom-edge midpoint -> top-edge midpoint
                    und = cv2.undistortPoints(corners.reshape(-1, 1, 2), K, D).reshape(-1, 2)
                    top, bot = (und[0] + und[1]) / 2, (und[2] + und[3]) / 2  # corner order (-1,1),(1,1),(1,-1),(-1,-1)
                    d = top - bot
                    m = und.mean(0)
                    if np.linalg.norm(d) > 1e-6:
                        d /= np.linalg.norm(d)
                        ys.append((d, m))
                # robot centre: behind the tag along the viewing ray
                depth = 0.045 if fam == "tag16h5" else 0.055
                pts[(int(r["instant"]), t2r[key])].append(t + depth * t / np.linalg.norm(t))
        # Vertical vanishing direction: the image of world-up at normalized point m
        # is parallel to (u_x - x u_z, u_y - y u_z), so each tag gives one linear
        # constraint  -dy*u_x + dx*u_y + (dy*x - dx*y)*u_z = 0. Solve robustly.
        A = np.array([[-d[1], d[0], d[1] * m[0] - d[0] * m[1]] for d, m in ys])
        w = np.ones(len(A))
        for _ in range(5):  # iteratively reweighted (ignores tilted / handled robots)
            u = np.linalg.svd(A * w[:, None], full_matrices=False)[2][-1]
            r = np.abs(A @ u)
            w = 1 / np.maximum(r, np.median(r))
        mean_dir = np.mean([d for d, _ in ys], axis=0)  # image up = negative image y
        pred = np.array([u[0] - m[0] * u[2], u[1] - m[1] * u[2]])
        if pred @ mean_dir < 0:
            u = -u
        ups[c] = u / np.linalg.norm(u)
        robot_pts[c] = {k: np.mean(v, axis=0) for k, v in pts.items()}
        print(f"   {c:12s} up axis from {len(ys)} side-tag views: {np.round(ups[c], 3)} "
              f"(camera looks {'down' if ups[c][2] < 0 else 'up'} {abs(np.degrees(np.arcsin(np.clip(ups[c][2], -1, 1)))):.0f} deg)")
    R0 = {c: rot_up_to(ups[c]) for c in cams}

    def world(c, psi):
        R = R0[c] @ rz(psi)
        return {k: centres_w[c] + R.T @ v for k, v in robot_pts[c].items()}

    psi = {c: 0.0 for c in cams}
    grid = np.radians(np.arange(0, 360, 2.0))
    # heading of each camera = the one that best agrees with all others (coordinate descent)
    order = sorted(cams, key=lambda c: -len(robot_pts[c]))
    for sweep in range(4):
        for c in order:
            others = {}
            for o in cams:
                if o == c or (sweep == 0 and order.index(o) > order.index(c)):
                    continue
                for k, v in world(o, psi[o]).items():
                    others.setdefault(k, []).append(v)
            others = {k: np.mean(v, axis=0) for k, v in others.items()}
            common = [k for k in robot_pts[c] if k in others]
            if len(common) < 10:
                # first camera (or no overlap yet): point the optical axis toward the arena centre
                best, best_cost = 0.0, np.inf
                for g in grid:
                    R = R0[c] @ rz(g)
                    axis_w = R.T @ np.array([0, 0, 1.0])
                    to_centre = np.array([1.0, 1.0, 1.0]) - centres_w[c]
                    cost = -axis_w[:2] @ to_centre[:2] / np.linalg.norm(to_centre[:2])
                    if cost < best_cost:
                        best, best_cost = g, cost
                psi[c] = best
                continue
            A = np.array([robot_pts[c][k] for k in common])
            B = np.array([others[k] for k in common])
            costs = [np.median(np.linalg.norm(centres_w[c] + A @ (R0[c] @ rz(g)) - B, axis=1)) for g in grid]
            psi[c] = grid[int(np.argmin(costs))]
            if sweep == 3:
                print(f"   {c:12s} heading {np.degrees(psi[c]):5.0f} deg, cross-camera median disagreement "
                      f"{min(costs):.3f} m over {len(common)} shared robot sightings")
    rots = {c: R0[c] @ rz(psi[c]) for c in cams}
    return rots, tag_pose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("synced_tags")
    ap.add_argument("rig")
    ap.add_argument("--name", required=True)
    ap.add_argument("--robots", default="robots.json")
    ap.add_argument("--min-side", type=float, default=25)
    ap.add_argument("--holdout-z", nargs="*", default=[], help="cameras whose measured z is not used")
    ap.add_argument("--prior-sigma-m", type=float, default=0.05)
    ap.add_argument("--pixel-sigma", type=float, default=0.5)
    ap.add_argument("--floor-z-guess", type=float, default=0.52, help="initial floor camera height (m); solved for")
    ap.add_argument("--max-tag-views", type=int, default=4000)
    ap.add_argument("--f0", type=float, default=1500.0, help="initial focal length (px)")
    ap.add_argument("--k0", type=float, nargs=2, default=[0.0, 0.0], help="initial k1 k2")
    ap.add_argument("--no-f-search", action="store_true", help="keep --f0 instead of rescaling it to the tape layout")
    args = ap.parse_args()

    rig = json.loads(Path(args.rig).read_text())
    tags = rig["robots"]
    objp = {"tag16h5": tag_object_points("tag16h5", tags["tag16h5_size_m"] * 1000, 0, tags["enclosure_diameter_m"] * 1000, False) / 1000,
            "tag25h9": tag_object_points("tag25h9", 0, tags["tag25h9_size_m"] * 1000, 0, True) / 1000}
    objp = {k: np.float64(v) for k, v in objp.items()}

    obs = load_observations(args.synced_tags, args.robots, args.min_side)
    keys = sorted(obs)
    if len(keys) > args.max_tag_views:  # keep a time-spread subset
        keys = keys[:: int(np.ceil(len(keys) / args.max_tag_views))]
    obs = {k: obs[k] for k in keys}
    cams = sorted({c for v in obs.values() for c in v}, key=lambda c: (c != "blue_rod", c))
    n_cam_obs = sum(len(v) for v in obs.values())
    print(f"{len(obs)} tag views seen by 2+ cameras ({n_cam_obs} camera observations), cameras {cams}")

    meas = {c: rig["cameras"][c]["position_m"] for c in cams}
    target = np.array([[m[0], m[1], m[2] if m[2] is not None else args.floor_z_guess] for m in meas.values()])

    centres_w = {c: np.array([m[0], m[1], m[2] if m[2] is not None else args.floor_z_guess]) for c, m in meas.items()}
    rots, tag_pose = geometric_init(args.synced_tags, args.robots, cams, centres_w, objp, args.f0, args.k0,
                                    args.min_side)
    cam_params = []
    for c in cams:
        R = rots[c]
        cam_params += list(cv2.Rodrigues(R)[0].ravel()) + list(-R @ centres_w[c])
    tag_params = []
    for key in keys:  # tag pose in world from the camera that saw it largest
        cam = max(obs[key], key=lambda c: np.ptp(obs[key][c][:, 0]))
        Rt, tt = tag_pose[(key[0], key[1], cam)]
        R = rots[cam]
        tag_params += list(cv2.Rodrigues(R.T @ Rt)[0].ravel()) + list(centres_w[cam] + R.T @ tt)
    x0 = np.r_[[args.f0, args.k0[0], args.k0[1]], cam_params, tag_params]

    nc, nt = len(cams), len(keys)
    cam_idx = {c: i for i, c in enumerate(cams)}
    rows = [(j, cam_idx[c], obs[k][c], k[1].split(":")[0]) for j, k in enumerate(keys) for c in obs[k]]
    priors = [(cam_idx[c], a, v) for c in cams for a, v in enumerate(meas[c])
              if v is not None and not (a == 2 and c in args.holdout_z)]

    def residuals(x):
        intr = x[:3]
        cp = x[3:3 + 6 * nc].reshape(nc, 6)
        tp = x[3 + 6 * nc:].reshape(nt, 6)
        out = []
        for j, ci, corners, fam in rows:
            Rt, _ = cv2.Rodrigues(tp[j, :3])
            pw = objp[fam] @ Rt.T + tp[j, 3:]
            uv, _ = project(pw, cp[ci, :3], cp[ci, 3:], intr)
            out.append((uv - corners).ravel() / args.pixel_sigma)
        for ci, a, v in priors:
            R, _ = cv2.Rodrigues(cp[ci, :3])
            centre = -R.T @ cp[ci, 3:]
            out.append([(centre[a] - v) / args.prior_sigma_m])
        return np.concatenate(out)

    m = 8 * len(rows) + len(priors)
    sp = lil_matrix((m, len(x0)), dtype=int)
    r = 0
    for j, ci, _, _ in rows:
        sp[r:r + 8, 0:3] = 1
        sp[r:r + 8, 3 + 6 * ci:9 + 6 * ci] = 1
        sp[r:r + 8, 3 + 6 * nc + 6 * j:9 + 6 * nc + 6 * j] = 1
        r += 8
    for ci, _, _ in priors:
        sp[r, 3 + 6 * ci:9 + 6 * ci] = 1
        r += 1
    sp = sp.tocsr()

    def solve(x_start, free_intr, label):
        """Stage solve; with free_intr=False the lens is held fixed."""
        if free_intr:
            fun, xs, jac = residuals, x_start, sp
        else:
            intr0 = x_start[:3]
            fun = lambda xr: residuals(np.r_[intr0, xr])  # noqa: E731
            xs, jac = x_start[3:], sp[:, 3:]
        print(f"   {label}: {len(xs)} parameters, {m} residuals")
        res = least_squares(fun, xs, jac_sparsity=jac, loss="huber", f_scale=3.0, x_scale="jac",
                            max_nfev=100, verbose=2)
        x = res.x if free_intr else np.r_[x_start[:3], res.x]
        return x, res

    x, _ = solve(x0, False, "stage 1, lens fixed")
    x, res = solve(x, True, "stage 2, all free")
    rr = residuals(x)[:8 * len(rows)].reshape(-1, 2) * args.pixel_sigma
    per_corner = np.linalg.norm(rr, axis=1)
    intr = x[:3]
    cp = x[3:3 + 6 * nc].reshape(nc, 6)
    cam_of_corner = np.repeat([ci for _, ci, _, _ in rows], 4)
    for c in cams:
        e = per_corner[cam_of_corner == cam_idx[c]]
        print(f"   {c:12s} reprojection median {np.median(e):.2f}px over {len(e) // 4} tag views")
    print(f"\nshared lens: f {intr[0]:.1f}px, k1 {intr[1]:+.4f}, k2 {intr[2]:+.4f}")
    print(f"reprojection error per corner: median {np.median(per_corner):.2f}px, "
          f"90th pct {np.percentile(per_corner, 90):.2f}px")
    cameras_out = {}
    for c in cams:
        R, _ = cv2.Rodrigues(cp[cam_idx[c], :3])
        centre = -R.T @ cp[cam_idx[c], 3:]
        mm = meas[c]
        dif = [None if v is None else round(float(centre[a] - v), 3) for a, v in enumerate(mm)]
        tag = " (z held out)" if c in args.holdout_z else ""
        print(f"  {c:12s} centre {np.round(centre, 3)}  measured {mm}  diff {dif}{tag}")
        cameras_out[c] = {"R_world_to_cam": R.tolist(), "t_world_to_cam": cp[cam_idx[c], 3:].tolist(),
                          "centre_m": centre.tolist(), "measured_m": mm, "diff_m": dif,
                          "z_held_out": c in args.holdout_z}

    out = {"name": args.name, "image_size": [W, H],
           "lens": {"model": "pinhole, radial k1 k2, principal point at image centre, shared by all cameras",
                    "f_px": float(intr[0]), "k1": float(intr[1]), "k2": float(intr[2]), "cx": CX, "cy": CY},
           "cameras": cameras_out,
           "stats": {"tag_views": nt, "camera_observations": len(rows),
                     "reproj_median_px": float(np.median(per_corner)),
                     "reproj_p90_px": float(np.percentile(per_corner, 90)),
                     "solver_status": res.message},
           "world_frame": rig["world_frame"]}
    Path("calib").mkdir(exist_ok=True)
    (Path("calib") / f"{args.name}_multicam.json").write_text(json.dumps(out, indent=2))
    print(f"wrote calib/{args.name}_multicam.json")


if __name__ == "__main__":
    main()
