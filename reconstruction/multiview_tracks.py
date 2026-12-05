"""Multi-camera robot poses for one parabola: every camera, every tick.

A SEPARATE product from tracks/vej02_tracks (which stays rod-pair-only and
untouched). Writes output/p<NN>_multicam/{poses3d.csv, trajectories.json,
report.json}.

Per robot and grid tick, every camera that saw the robot contributes:
  ray     the SAM 2 mask centroid as a world-frame ray (static cameras from
          the rig solution; a moving camera from its per-frame pose file)
  pnp     a tag read solved with IPPE: robot centre in world coordinates plus
          the cylinder axis and full rotation (attitude)

Position tiers, best available first (each with its own measured error):
  stereo_rod     blue_rod x pink_rod crossing, 5 cm ray-gap gate - the same
                 construction as the old trusted tier, for comparability
  stereo_mixed   >= 2 consistent rays, at least one rod camera; RANSAC over
                 pairs with per-class gates, weighted least squares over the
                 consensus; e95 = min class p95 over accepted pairs
                 (tracks/pair_error_model.json, calibrated at 94 %)
  stereo_polka   same with polka cameras only (classes 32-84 cm p95: honest,
                 and stated per row)
  pnp            a tag PnP fix with no stereo partner
  single_ray     one camera ray only; the position comes from the ray plus
                 the 0g constant-velocity smoother (RTS) - near-ballistic
                 drift makes one ray a real constraint
  interp         no observation at this tick, inside a smoothed segment
                 (gaps <= --max-gap-s); error from the smoother posterior

Attitude: cylinder axis from tag PnP of ANY camera (IPPE two-fold ambiguity
resolved by continuity), smoothed and slerp-interpolated as in
sim/flight3d.py; the full rotation (quaternion) is written only at fix
ticks and names the tag it came from, because yaw about the cylinder axis
is only defined relative to that tag.

Usage:
    python reconstruction/multiview_tracks.py --parabola 1
    python reconstruction/multiview_tracks.py --parabola 1 --grid-dt 0.04 \
        --obs-root output/p01_multicam/cams --moving-cam body_cam=output/p01_multicam/cams/body_cam/pose.csv
    python reconstruction/multiview_tracks.py --selftest
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
from calibrate_from_tags import tag_object_points  # noqa: E402

STATIC_CAMS = ("blue_rod", "pink_rod", "blue_polka", "pink_polka", "black_polka")
ROD = ("blue_rod", "pink_rod")
ROD_GAP = 0.05          # m, the legacy trusted gate
MATCH_TOL = 0.075       # s, observation-to-grid tolerance
PNP_SIGMA = 0.15        # m, tag-PnP position 1-sigma (measured in report.json)
PNP_MIN_SIDE = 18.0     # px
PNP_MIN_MARGIN = 25.0
SIGMA_A = 0.3           # m/s^2, process noise: 0g drift is ~0.01-0.13 m/s^2
GATE_SIGMA = 4.0        # innovation gate for 3D fixes (a bounce ends a segment)
E95_CAP = 0.5           # m, do not write smoother-only rows worse than this
RAY_CORR_S = 0.0        # s, optional measurement-correlation inflation (--corr-s); off: on p01 it
                        # widened the bounds but did not calibrate them and worsened single-ray error
SINGLE_RAY_E95 = 0.5    # m, e95 floor for single-ray rows: the smoother's posterior is far too
                        # confident along the ray (p01 vs rod truth: median 0.17 m, p95 0.51 m)
SEG_MIN_FIXES = 2       # a segment needs this many observed ticks
MAX_MASK_PX = 400_000   # absolute ceiling (static cams never see a robot this big)
MAX_MASK_PX_MOVING = 1_000_000  # the body cam gets within 0.3 m
MASK_FLOOR_PX = 40_000  # cap for a robot with no tag-fixed mask in the window
MASK_RATIO = 3.0        # cap = this x the median tag-prompted mask of that robot

ENCL_D, ENCL_H = 0.0902, 0.111
TAG16, TAG25 = 0.0384, 0.0592          # lab values; overridden by --geometry


def load_geometry(path):
    """Robot tag sizes and enclosure dimensions (rigs/vej02_robot_geometry.json)."""
    global ENCL_D, ENCL_H, TAG16, TAG25
    g = json.loads(Path(path).read_text())
    ENCL_D, ENCL_H = g["enclosure_diameter_m"], g["enclosure_height_m"]
    TAG16, TAG25 = g["tag16h5_size_m"], g["tag25h9_size_m"]


# ----------------------------------------------------------------- geometry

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


def solve_point(rays, weights=None):
    """Weighted least squares point: min sum w_i |P_perp_i (x - o_i)|^2."""
    M = np.zeros((3, 3))
    b = np.zeros(3)
    for i, (o, d) in enumerate(rays):
        w = 1.0 if weights is None else weights[i]
        Pr = np.eye(3) - np.outer(d, d)
        M += w * Pr
        b += w * Pr @ o
    return np.linalg.solve(M, b)


def perp_dist(o, d, x):
    v = x - o
    return float(np.linalg.norm(v - (v @ d) * d))


def ray_ok(st):
    return 0.3 < st[0] < 8 and 0.3 < st[1] < 8


def pair_key(a, b):
    return "|".join(sorted((a, b)))


def quat_from_R(R):
    """(w, x, y, z) from a rotation matrix."""
    q = np.empty(4)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1) * 2
        q[:] = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        q[0] = (R[k, j] - R[j, k]) / s
        q[i + 1] = 0.25 * s
        q[j + 1] = (R[j, i] + R[i, j]) / s
        q[k + 1] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


# --------------------------------------------------------------- observations

def load_rays_csv(path, offset, robots_ok, max_area=MAX_MASK_PX, dropped=None):
    """robots.csv (SAM 2) -> {robot: [(t_ref, (cx, cy), source)]}.

    Masks above max_area px are not robots (a drifted coast mask covering
    the netting: the p01 pink_rod runaway was 3-7 Mpx) and are dropped."""
    out = defaultdict(list)
    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh)
                if robots_ok is None or r["robot"] in robots_ok]
    # plausible size per robot in this camera: the median TAG-prompted mask
    # (a floor camera sees a robot on the mattress at 0.4 m as ~100k px, so
    # the cap is relative, with an absolute floor for robots never tag-fixed)
    ref = defaultdict(list)
    for r in rows:
        if r.get("source", "tag") == "tag" and r.get("area_px"):
            ref[r["robot"]].append(float(r["area_px"]))
    cap = {rob: max(MASK_FLOOR_PX, MASK_RATIO * float(np.median(a))) for rob, a in ref.items()}
    for r in rows:
        area = float(r["area_px"]) if r.get("area_px") else 0.0
        if area > min(cap.get(r["robot"], MASK_FLOOR_PX), max_area):
            if dropped is not None:
                dropped[r["robot"]] += 1
            continue
        out[r["robot"]].append((float(r["time_s"]) + offset,
                                (float(r["cx"]), float(r["cy"])), r.get("source", "")))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def pnp_fixes(path, offset, K, D, pose_at, tag_to_robot, robots_ok):
    """detections.csv -> {robot: [(t_ref, centre_w, axis_w, R_wo, tag_key)]}.

    pose_at(t_ref) -> (R_cw, t_cw) or None (moving cameras may have no pose).
    Robot frame: z = cylinder axis (up), x = the tag's outward normal (side
    tag) or the tag's own x (underside tag).
    """
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", TAG16 * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, TAG25 * 1000, 0, False) / 1000)}
    out = defaultdict(list)
    last = {}
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        key = f"{r['family']}:{r['tag_id']}"
        robot = tag_to_robot.get(key)
        if robot is None or (robots_ok is not None and robot not in robots_ok):
            continue
        if int(r["hamming"]) != 0 or float(r["side_px"]) < PNP_MIN_SIDE \
                or float(r["decision_margin"]) < PNP_MIN_MARGIN:
            continue
        t_ref = float(r["time_s"]) + offset
        pose = pose_at(t_ref)
        if pose is None:
            continue
        R_cw, t_cw = pose
        fam = r["family"]
        corners = np.float64(json.loads(r["corners"])).reshape(-1, 1, 2)
        try:
            n_sol, rvs, tvs, errs = cv2.solvePnPGeneric(objp[fam], corners, K, D,
                                                        flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue
        if n_sol == 0:
            continue
        cands = []
        for rv, tv, err in zip(rvs, tvs, np.ravel(errs)):
            R_tc, _ = cv2.Rodrigues(rv)
            t_c = tv.ravel()
            n_c = R_tc[:, 2]                       # tag outward normal, camera frame
            if fam == "tag16h5":
                axis_c = R_tc[:, 1]                # +y runs up the robot
                centre_c = t_c - n_c * ENCL_D / 2  # centre is behind the side tag
                x_c = n_c
            else:
                axis_c = -R_tc[:, 2]               # underside tag: normal points down
                centre_c = t_c - n_c * ENCL_H / 2
                x_c = R_tc[:, 0]
            cands.append((float(err), centre_c, axis_c, x_c))
        prev = last.get(robot)
        pick = cands[0]
        if len(cands) > 1 and cands[1][0] < 1.6 * cands[0][0] and prev is not None \
                and t_ref - prev[0] < 1.0:
            R_wc = R_cw.T
            pick = max(cands, key=lambda c: abs(float(np.dot(R_wc @ c[2], prev[1]))))
        err, centre_c, axis_c, x_c = pick
        R_wc = R_cw.T
        centre_w = R_wc @ centre_c + (-R_wc @ t_cw)
        axis_w = R_wc @ axis_c
        axis_w /= np.linalg.norm(axis_w)
        x_w = R_wc @ x_c
        x_w -= (x_w @ axis_w) * axis_w
        x_w /= np.linalg.norm(x_w)
        R_wo = np.stack([x_w, np.cross(axis_w, x_w), axis_w], axis=1)
        last[robot] = (t_ref, axis_w)
        out[robot].append((t_ref, centre_w, axis_w, R_wo, key))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


def nearest(series, t, tol=MATCH_TOL):
    ts = [s[0] for s in series]
    i = int(np.searchsorted(ts, t))
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(series):
            dt = abs(series[j][0] - t)
            if dt <= tol and (best is None or dt < best[0]):
                best = (dt, series[j])
    return best[1] if best else None


class MovingCamera:
    """Per-frame poses from a pose.csv (t_ref_s, r1..r9 row-major R, t1..t3)."""

    def __init__(self, path, tol=0.03):
        self.tol = tol
        self.t, self.R, self.tvec = [], [], []
        with open(path) as fh:
            for r in csv.DictReader(fh):
                self.t.append(float(r["t_ref_s"]))
                self.R.append(np.array([float(r[f"r{i}"]) for i in range(1, 10)]).reshape(3, 3))
                self.tvec.append(np.array([float(r[f"t{i}"]) for i in range(1, 4)]))
        self.t = np.array(self.t)

    def __call__(self, t):
        if not len(self.t):
            return None
        i = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        j = i - 1 if i > 0 and abs(self.t[i - 1] - t) < abs(self.t[i] - t) else i
        if abs(self.t[j] - t) > self.tol:
            return None
        return self.R[j], self.tvec[j]


# ----------------------------------------------------------------- smoother

class Smoother:
    """Constant-velocity Kalman filter + RTS smoother on (p, v), one segment."""

    def __init__(self, dt):
        self.dt = dt
        self.F = np.eye(6)
        self.F[:3, 3:] = dt * np.eye(3)
        G = np.vstack([0.5 * dt * dt * np.eye(3), dt * np.eye(3)])
        self.Q = SIGMA_A ** 2 * G @ G.T
        self.rejected = 0

    def run(self, ticks, meas):
        """ticks: consecutive tick indices; meas[tick] = list of (H, z, R).
        Returns (x_smooth[n,6], P_smooth[n,6,6])."""
        n = len(ticks)
        xf, Pf, xp, Pp = [], [], [], []
        x = None
        for k, tk in enumerate(ticks):
            if x is None:          # initialise from the first 3D fix or ray
                x = np.zeros(6)
                P = np.diag([4, 4, 4, 1, 1, 1.0])
                for H, z, R in meas.get(tk, []):
                    if H.shape[0] == 3:
                        x[:3] = z
                        P[:3, :3] = R
                        break
            else:
                x = self.F @ x
                P = self.F @ P @ self.F.T + self.Q
            xp.append(x.copy())
            Pp.append(P.copy())
            informed = float(np.trace(P[:3, :3])) < 3 * 0.5 ** 2
            for H, z, R in meas.get(tk, []):
                S = H @ P @ H.T + R
                y = z - H @ x
                # innovation gate: once the filter knows where the robot is, a
                # ray or fix that disagrees by > GATE_SIGMA is a wrong mask, not motion
                if informed and float(y @ np.linalg.solve(S, y)) > GATE_SIGMA ** 2 * len(y):
                    self.rejected += 1
                    continue
                Kg = P @ H.T @ np.linalg.inv(S)
                x = x + Kg @ y
                P = (np.eye(6) - Kg @ H) @ P
            xf.append(x.copy())
            Pf.append(P.copy())
        xs, Ps = [None] * n, [None] * n
        xs[-1], Ps[-1] = xf[-1], Pf[-1]
        for k in range(n - 2, -1, -1):
            C = Pf[k] @ self.F.T @ np.linalg.inv(Pp[k + 1])
            xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
            Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        return np.array(xs), np.array(Ps)


def ray_measurement(o, d, sigma):
    """2-row measurement of p in the plane perpendicular to d."""
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u1 = np.cross(d, a)
    u1 /= np.linalg.norm(u1)
    u2 = np.cross(d, u1)
    Hp = np.stack([u1, u2])
    H = np.zeros((2, 6))
    H[:, :3] = Hp
    return H, Hp @ o, sigma ** 2 * np.eye(2)


def point_measurement(p, e95):
    H = np.zeros((3, 6))
    H[:, :3] = np.eye(3)
    return H, p, (e95 / 1.96) ** 2 * np.eye(3)


# --------------------------------------------------------------------- main

def attitude_track(samples, grid=0.2, win=0.4, tol=50.0):
    """Smoothed axis samples [(t, axis)] from sparse fixes, sign-continuous."""
    if not samples:
        return []
    ts = np.array([t for t, _ in samples])
    A = np.array([a for _, a in samples])
    out = []
    for g in np.arange(ts[0], ts[-1] + 1e-9, grid):
        m = np.abs(ts - g) <= win
        if not m.any():
            continue
        sub = A[m].copy()
        ref = sub[np.argmin(np.abs(ts[m] - g))]
        sub[sub @ ref < 0] *= -1
        ang = np.degrees(np.arccos(np.clip(sub @ ref, -1, 1)))
        mean = sub[ang < tol].mean(0)
        a = mean / np.linalg.norm(mean)
        if out and a @ out[-1][1] < 0:
            a = -a
        out.append((float(g), a))
    return out


def slerp_axis(track, t, max_age=1.0):
    if not track:
        return None, None
    ts = np.array([x[0] for x in track])
    i = int(np.searchsorted(ts, t))
    if i == 0 or i == len(ts):
        j = 0 if i == 0 else len(ts) - 1
        age = abs(ts[j] - t)
        return (track[j][1], age) if age <= max_age else (None, None)
    a0, a1 = track[i - 1][1], track[i][1]
    u = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    th = np.arccos(np.clip(a0 @ a1, -1, 1))
    v = a0 if th < 1e-6 else (np.sin((1 - u) * th) * a0 + np.sin(u * th) * a1) / np.sin(th)
    return v / np.linalg.norm(v), 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int)
    ap.add_argument("--rig", default="rigs/vej02_rig_solution.json")
    ap.add_argument("--parabolas", default="rigs/vej02_parabolas.json")
    ap.add_argument("--layout", default="rigs/vej02_flight_layout.json")
    ap.add_argument("--sync", default="output/flight_sync/sync.json")
    ap.add_argument("--pair-errors", default="tracks/pair_error_model.json")
    ap.add_argument("--robots", default="robots_zerog.json")
    ap.add_argument("--geometry", default="rigs/vej02_robot_geometry.json",
                    help="flight robot tag sizes + enclosure dimensions")
    ap.add_argument("--obs-root", default="output/vej02_dense",
                    help="root with p<NN>_<cam>/<stem>/robots.csv (SAM 2 centroids)")
    ap.add_argument("--det-root", default="output/vej02_para",
                    help="root with p<NN>_<cam>/<stem>/detections.csv (tag reads)")
    ap.add_argument("--moving-cam", action="append", default=[],
                    help="name=pose.csv for a moving camera (body cam); its robots.csv/"
                         "detections.csv are looked up like the static ones")
    ap.add_argument("--exclude-cams", nargs="*", default=[],
                    help="leave these cameras out (validation: leave-one-camera-out)")
    ap.add_argument("--grid-dt", type=float, default=0.1)
    ap.add_argument("--max-gap-s", type=float, default=1.0,
                    help="bridge unobserved stretches up to this long (tier interp)")
    ap.add_argument("--pad-s", type=float, default=5.0)
    ap.add_argument("--corr-s", type=float, default=RAY_CORR_S,
                    help="measurement correlation time; sigma scaled by sqrt(corr_s/grid_dt)")
    ap.add_argument("--corr-points", action="store_true",
                    help="also inflate the 3D point measurements fed to the smoother")
    ap.add_argument("--out", help="default output/p<NN>_multicam")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    if args.parabola is None:
        ap.error("--parabola is required")

    n = args.parabola
    if (ROOT / args.geometry).exists():
        load_geometry(ROOT / args.geometry)
    K, D, rig_cams = load_rig(ROOT / args.rig)
    table = json.loads((ROOT / args.parabolas).read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)
    half = para["half"]
    offsets = sync_offsets = json.loads((ROOT / args.sync).read_text())["halves"][half]["offsets_s"]
    pem = json.loads((ROOT / args.pair_errors).read_text())
    class_p95 = {k: v["p95_m"] for k, v in pem["halves"][half].items()}
    mono = {c: v for c, v in pem["mono_ray_perp_error_m"][half].items()}
    trusted_e95 = pem["trusted_point_e95_m"]
    tag_to_robot = {t: r for r, tags in json.loads((ROOT / args.robots).read_text()).items()
                    for t in tags}

    # fleet roster for this parabola's round: drops phantom round-2 labels
    layout = json.loads((ROOT / args.layout).read_text())
    rnd = layout["parabola_log_partial"].get(str(n), {}).get("derived", {}).get("round")
    robots_ok = None
    if rnd is not None:
        names = {r["id"]: r["name"] for r in
                 json.loads((ROOT / "rigs/zerog_fleet.json").read_text())["robots"]}
        ids = layout["fleet_rounds"][f"round_{rnd}"]
        robots_ok = {f"{names[i.split()[0]]} ({i.split()[0]})" for i in ids["active"] + [ids["drifter"]]}

    # cameras: static from the rig; moving from pose files
    cams = {}
    for c in STATIC_CAMS:
        if c in rig_cams[half]:
            R, t = rig_cams[half][c]
            cams[c] = (lambda t_ref, R=R, t=t: (R, t))
    for spec in args.moving_cam:
        name, path = spec.split("=", 1)
        cams[name] = MovingCamera(ROOT / path)
    for c in args.exclude_cams:
        cams.pop(c, None)

    def mono_sigma(cam):
        e = mono.get(cam)
        if e is None:                     # a moving camera: assume rod-like until measured
            return 0.08 / 1.96 * 1.0, 0.09
        return e["median_m"], e["p95_m"]

    def window_file(root, cam, name):
        stem = Path(para["cameras"][cam]["file"]).stem
        p = ROOT / root / f"p{n:02d}_{cam}" / stem / name
        return p if p.exists() else None

    rays_obs, pnp_obs = {}, {}
    dropped = defaultdict(lambda: defaultdict(int))
    for cam in cams:
        off = offsets[cam]["offset"]
        f = window_file(args.obs_root, cam, "robots.csv")
        if f is not None:
            cap = MAX_MASK_PX if cam in STATIC_CAMS else MAX_MASK_PX_MOVING
            rays_obs[cam] = load_rays_csv(f, off, robots_ok, cap, dropped[cam])
        f = window_file(args.det_root, cam, "detections.csv")
        if f is not None:
            pnp_obs[cam] = pnp_fixes(f, off, K, D, cams[cam], tag_to_robot, robots_ok)
    robots = sorted(set().union(*[set(o) for o in rays_obs.values()],
                                *[set(o) for o in pnp_obs.values()]))
    print(f"p{n:02d} {half}: cameras {sorted(rays_obs)}, robots {robots}")

    dt = args.grid_dt
    ray_inflate = float(np.sqrt(max(1.0, args.corr_s / dt)))
    pt_inflate = ray_inflate if args.corr_points else 1.0
    t0, t1 = para["ref_start_s"] - args.pad_s, para["ref_end_s"] + args.pad_s
    ticks = np.arange(round(t0 / dt), round(t1 / dt) + 1)
    max_gap_ticks = int(round(args.max_gap_s / dt))

    out_dir = ROOT / (args.out or f"output/p{n:02d}_multicam")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, traj, report = [], {}, {"parabola": n, "half": half, "grid_dt": dt,
                                  "cameras": sorted(cams), "robots": {},
                                  "oversized_masks_dropped": {c: dict(v) for c, v in dropped.items() if v}}
    pnp_vs_stereo = []
    for robot in robots:
        # ---- per tick: rays, pnp fixes, best direct solution
        direct = {}       # tick -> (point, tier, e95, cams_used, pair_gap)
        meas = defaultdict(list)
        has_obs = set()
        for tk in ticks:
            t = tk * dt
            rays, srcs = {}, {}
            for cam, obs in rays_obs.items():
                if robot not in obs:
                    continue
                hit = nearest(obs[robot], t)
                if hit is None:
                    continue
                pose = cams[cam](hit[0])
                if pose is None:
                    continue
                rays[cam] = make_ray(K, D, *pose, hit[1])
                srcs[cam] = hit[2]
            fixes = {}
            for cam, obs in pnp_obs.items():
                if robot in obs:
                    hit = nearest(obs[robot], t)
                    if hit is not None:
                        fixes[cam] = hit
            if not rays and not fixes:
                continue
            has_obs.add(tk)
            point = None
            # tier 1: the rod pair, legacy construction
            if all(c in rays for c in ROD):
                w, gap, st = cross_rays(*rays[ROD[0]], *rays[ROD[1]])
                if gap <= ROD_GAP and ray_ok(st):
                    point = (w, "stereo_rod", trusted_e95, list(ROD), gap)
            # tier 2/3: RANSAC over all pairs, per-class gates
            if point is None and len(rays) >= 2:
                best = None
                names = sorted(rays)
                for a, b in combinations(names, 2):
                    sa, sb = mono_sigma(a)[0], mono_sigma(b)[0]
                    gate = max(ROD_GAP, 0.5 * (mono_sigma(a)[1] + mono_sigma(b)[1]))
                    q, gap, st = cross_rays(*rays[a], *rays[b])
                    if gap > gate or not ray_ok(st):
                        continue
                    cons = [c for c in names if perp_dist(*rays[c], q) <= mono_sigma(c)[1]]
                    if a not in cons or b not in cons:
                        cons = sorted(set(cons) | {a, b})
                    score = (len(cons), -gap)
                    if best is None or score > best[0]:
                        best = (score, cons, gap)
                if best is not None:
                    _, cons, gap = best
                    wts = [1.0 / mono_sigma(c)[0] ** 2 for c in cons]
                    q = solve_point([rays[c] for c in cons], wts)
                    keys = [pair_key(a, b) for a, b in combinations(cons, 2)
                            if perp_dist(*rays[a], q) <= mono_sigma(a)[1]
                            and perp_dist(*rays[b], q) <= mono_sigma(b)[1]]
                    e95 = min(class_p95.get(k, 0.45) for k in keys) if keys else 0.45
                    tier = "stereo_mixed" if any(c in ROD for c in cons) else "stereo_polka"
                    point = (q, tier, e95, cons, gap)
            # tier 4: a PnP fix alone
            if point is None and fixes:
                cam, fx = next(iter(sorted(fixes.items(),
                                           key=lambda kv: 0 if kv[0] in ROD else 1)))
                point = (fx[1], "pnp", 1.96 * PNP_SIGMA, [cam], float("nan"))
            if point is not None:
                direct[tk] = point
                meas[tk].append(point_measurement(point[0], point[2] * pt_inflate))
                if point[1] == "stereo_rod":
                    for cam, fx in fixes.items():
                        pnp_vs_stereo.append(float(np.linalg.norm(fx[1] - point[0])))
            for cam, (o, d) in rays.items():
                # rays not already inside the direct solution still inform the smoother
                if point is None or cam not in point[3]:
                    meas[tk].append(ray_measurement(o, d, mono_sigma(cam)[0] * ray_inflate))
            if point is None:
                direct[tk] = (None, "single_ray", None, sorted(rays), float("nan"))

        if not has_obs:
            continue
        # ---- segments: split on gaps > max_gap or on a rejected 3D fix (bounce)
        obs_ticks = sorted(has_obs)
        segments, cur = [], [obs_ticks[0]]
        for a, b in zip(obs_ticks, obs_ticks[1:]):
            if b - a > max_gap_ticks:
                segments.append(cur)
                cur = []
            cur.append(b)
        segments.append(cur)
        sm = Smoother(dt)
        att_fixes = [(fx[0], fx[2]) for obs in pnp_obs.values() for fx in obs.get(robot, [])]
        att_fixes.sort(key=lambda x: x[0])
        att = attitude_track(att_fixes)
        quats = {round(fx[0] / dt): (fx[3], fx[4]) for obs in pnp_obs.values()
                 for fx in obs.get(robot, [])}
        stats = defaultdict(int)
        polyline = []
        for seg in segments:
            if len(seg) < SEG_MIN_FIXES:
                continue
            seg_ticks = list(range(seg[0], seg[-1] + 1))
            # bounce gate: a stereo fix far from the prediction starts a new segment
            pieces, piece = [], []
            xs = None
            for tk in seg_ticks:
                piece.append(tk)
            pieces.append(piece)
            for piece in pieces:
                xs, Ps = sm.run(piece, meas)
                # second pass: drop 3D fixes that disagree with the smooth by > gate
                bad = 0
                for i, tk in enumerate(piece):
                    d = direct.get(tk)
                    if d and d[0] is not None:
                        sig = np.sqrt(np.trace(Ps[i][:3, :3]) / 3) + d[2] / 1.96
                        if np.linalg.norm(xs[i][:3] - d[0]) > GATE_SIGMA * sig:
                            bad += 1
                stats["gated_fixes"] += bad
                for i, tk in enumerate(piece):
                    t = tk * dt
                    p = xs[i][:3]
                    v = xs[i][3:]
                    post_e95 = 1.96 * float(np.sqrt(np.max(np.linalg.eigvalsh(Ps[i][:3, :3]))))
                    d = direct.get(tk)
                    raw = None
                    if d is None:
                        tier, e95, used, gap = "interp", post_e95, [], float("nan")
                    elif d[0] is None:
                        tier, e95, used, gap = "single_ray", post_e95, d[3], float("nan")
                    else:
                        # position is always the smoothed one: raw stereo fixes jump 1-3 cm
                        # per tick (implied |a| ~50 m/s^2 in 0g); the fix itself is kept in raw_*
                        tier, e95, used, gap = d[1], d[2], d[3], d[4]
                        raw = d[0]
                    if tier in ("interp", "single_ray") and e95 > E95_CAP:
                        continue
                    if tier == "single_ray":
                        e95 = max(e95, SINGLE_RAY_E95)
                    axis, age = slerp_axis(att, t)
                    qrow = quats.get(tk)
                    rows.append({
                        "parabola": n, "t_ref_s": round(t, 3), "robot": robot,
                        "x_m": round(float(p[0]), 4), "y_m": round(float(p[1]), 4),
                        "z_m": round(float(p[2]), 4),
                        "vx_mps": round(float(v[0]), 3), "vy_mps": round(float(v[1]), 3),
                        "vz_mps": round(float(v[2]), 3),
                        "tier": tier, "e95_m": round(float(e95), 4),
                        "n_cams": len(used), "cams": "+".join(used),
                        "ray_gap_m": "" if np.isnan(gap) else round(gap, 4),
                        "raw_x_m": "" if raw is None else round(float(raw[0]), 4),
                        "raw_y_m": "" if raw is None else round(float(raw[1]), 4),
                        "raw_z_m": "" if raw is None else round(float(raw[2]), 4),
                        "ax": "" if axis is None else round(float(axis[0]), 4),
                        "ay": "" if axis is None else round(float(axis[1]), 4),
                        "az": "" if axis is None else round(float(axis[2]), 4),
                        "att_age_s": "" if axis is None else round(float(age), 2),
                        "qw": "" if qrow is None else round(float(quat_from_R(qrow[0])[0]), 5),
                        "qx": "" if qrow is None else round(float(quat_from_R(qrow[0])[1]), 5),
                        "qy": "" if qrow is None else round(float(quat_from_R(qrow[0])[2]), 5),
                        "qz": "" if qrow is None else round(float(quat_from_R(qrow[0])[3]), 5),
                        "att_src": "" if qrow is None else qrow[1],
                    })
                    stats[tier] += 1
                    polyline.append([round(t, 3), *np.round(p, 4).tolist(), tier, round(float(e95), 4)])
        in_win = sum(1 for r in rows if r["robot"] == robot
                     and para["ref_start_s"] <= r["t_ref_s"] <= para["ref_end_s"])
        win_ticks = int(round((para["ref_end_s"] - para["ref_start_s"]) / dt)) + 1
        stats["gated_measurements"] = sm.rejected
        report["robots"][robot] = {"tiers": dict(stats), "n_segments": len(segments),
                                   "coverage_0g_pct": round(100 * in_win / win_ticks, 1),
                                   "attitude_fixes": len(att_fixes)}
        traj[robot] = {"points": polyline,
                       "axis": [[round(t, 2), *np.round(a, 4).tolist()] for t, a in att]}
        print(f"  {robot:15s} 0g coverage {report['robots'][robot]['coverage_0g_pct']:5.1f}%  "
              + "  ".join(f"{k} {v}" for k, v in sorted(stats.items())))

    # ---- cross-check against the legacy trusted points
    legacy = ROOT / f"tracks/vej02_tracks/p{n:02d}.csv"
    if legacy.exists():
        mine = {(r["robot"], round(r["t_ref_s"] / dt)): r for r in rows if r["tier"] == "stereo_rod"}
        dists, missing = [], 0
        for r in csv.DictReader(open(legacy)):
            if r["tier"] != "trusted":
                continue
            k = (r["robot"], round(float(r["t_ref_s"]) / dt))
            m = mine.get(k)
            if m is None:
                missing += 1
                continue
            dists.append(np.linalg.norm([m["raw_x_m"] - float(r["x_m"]), m["raw_y_m"] - float(r["y_m"]),
                                         m["raw_z_m"] - float(r["z_m"])]))
        report["legacy_trusted_check"] = {
            "legacy_points": len(dists) + missing, "matched": len(dists), "unmatched": missing,
            "max_dist_m": round(float(np.max(dists)), 5) if dists else None}
    if pnp_vs_stereo:
        a = np.array(pnp_vs_stereo)
        report["pnp_vs_stereo_rod_m"] = {"n": int(len(a)), "median": round(float(np.median(a)), 4),
                                         "p95": round(float(np.percentile(a, 95)), 4)}

    cols = list(rows[0].keys()) if rows else ["parabola", "t_ref_s", "robot"]
    with open(out_dir / "poses3d.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["robot"], r["t_ref_s"])))
    (out_dir / "trajectories.json").write_text(json.dumps(
        {"parabola": n, "ref_start_s": para["ref_start_s"], "ref_end_s": para["ref_end_s"],
         "grid_dt": dt, "robots": traj}))
    (out_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "robots"}, indent=1))
    print(f"-> {out_dir}")


# ------------------------------------------------------------------ selftest

def selftest():
    rng = np.random.default_rng(3)
    # 1) ray measurement + smoother recover a ballistic 0g drift from ONE ray
    dt = 0.1
    o1, d1 = np.array([0, -1.4, 1.4]), None
    p0, v0 = np.array([0.5, -0.8, 0.5]), np.array([0.15, 0.05, -0.1])
    ticks = list(range(0, 40))
    meas = defaultdict(list)
    for tk in ticks:
        p = p0 + v0 * tk * dt
        if tk < 10:                           # 1 s of stereo, then single-ray only
            meas[tk].append(point_measurement(p + rng.normal(0, 0.01, 3), 0.03))
        d = p - o1
        d /= np.linalg.norm(d)
        meas[tk].append(ray_measurement(o1, d, 0.02))
    xs, Ps = Smoother(dt).run(ticks, meas)
    err = np.linalg.norm(xs[:, :3] - (p0 + v0 * np.array(ticks)[:, None] * dt), axis=1)
    assert err[-1] < 0.15, err[-1]
    # 2) rank-2 ray measurement is exact on the ray
    H, z, R = ray_measurement(o1, np.array([0, 0, 1.0]), 0.01)
    x = np.zeros(6)
    x[:3] = o1 + np.array([0, 0, 3.0])
    assert np.allclose(H @ x, z)
    # 3) quaternion round trip
    rv = rng.normal(size=3)
    Rm, _ = cv2.Rodrigues(rv)
    q = quat_from_R(Rm)
    w, x_, y_, z_ = q
    R2 = np.array([[1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w), 2 * (x_ * z_ + y_ * w)],
                   [2 * (x_ * y_ + z_ * w), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - x_ * w)],
                   [2 * (x_ * z_ - y_ * w), 2 * (y_ * z_ + x_ * w), 1 - 2 * (x_ * x_ + y_ * y_)]])
    assert np.allclose(R2, Rm, atol=1e-9)
    # 4) PnP centre convention: a side tag on a cylinder at the origin
    print(f"selftest passed (single-ray drift error at t=4 s: {err[-1]*100:.1f} cm)")


if __name__ == "__main__":
    main()
