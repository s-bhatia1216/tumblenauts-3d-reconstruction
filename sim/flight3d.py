"""VEJ02 flight footage next to the world-frame 3D reconstruction, in matplotlib.

Each video covers one parabola end to end: hyper-g pull-up (robots held, the
injection countdown running), the microgravity window, and the hyper-g
pull-out after recovery (--pre-s/--post-s set the padding). The flight-profile
band across the top shows the full parabola (amber = hyper-g, shaded = 0g)
with the replay cursor, plus a 16-dot strip locating this parabola in the
flight.

Left: the synced video of any of the five cameras (--camera, default
blue_rod), robots outlined from the dense segmentation (output/vej02_dense).
Right: the triangulated two-tier tracks (tracks/vej02_tracks) in arena-box
coordinates, with:
  arena box + net          the -z net face at z = 0
  cylinder                 the tumblenaut at true size (90 x 111 mm), in its
                           color measured from the footage
                           (rigs/vej02_robot_colors.json); attitude from tag
                           PnP fixes (output/vej02_para detections),
                           slerp-interpolated between fixes
  halo                     the tier's error bound around the centre
                           (trusted +-0.068 m, low-trust +-0.225 m)
  trail                    last 3 s
  pair line + label        robot-robot distance; red within d_min + e_pair,
                           amber under 0.5 m
  camera frusta            all five fixed cameras: rod pair up on the rods
                           (z ~ 1.4 m), polka cameras on the floor; the one
                           being shown is bold

Attitude honesty: the cylinder axis comes from real tag poses only. Robots
with no attitude fix in the window are drawn axis-up and get no tumble-rate
line; between sparse fixes the axis follows the great circle.

Unlike sim/real3d.py (single camera, camera-relative), positions here are the
fused blue_rod x pink_rod triangulation in one world frame.

Usage:
    python sim/flight3d.py --parabola 7 --show
    python sim/flight3d.py --parabola 7 --save sim/out/flight3d/p07_top_blue_rod.mp4
    python sim/flight3d.py --parabola 8 --camera black_polka --save ...
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
import video_io  # noqa: E402
from calibrate_from_tags import tag_object_points  # noqa: E402

FOOTAGE = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka"}
RODS = ("blue_rod", "pink_rod")
FALLBACK = {"Pembroke (Z3)": "#2a78d6", "Wakanda (Z4)": "#eb6834", "Dora (Z5)": "#1baf7a",
            "Barbie (Z6)": "#c98500", "Midnight (Z1)": "#d55181", "Sunset (Z7)": "#008300",
            "Mermaid (Z10)": "#6250d6", "Frozen (Z9)": "#e34948"}
DANGER, WARN, INK, MUTED = "#C8323F", "#C98A00", "#16202B", "#5A6878"
ZEROG_BAND = "#dce8f4"
OFFSET = np.array([0.35, 2.00, 0.20])  # world -> box frame (same as safety/replay_flight.py)
BOX = (2.30, 2.00, 2.20)
ROBOT_R, ROBOT_H = 0.0451, 0.111  # enclosure radius / height (rigs/2026-10-15_arena.json)
DRAW_SCALE = 1.8                  # cylinder display magnification (captioned on the figure)
TRAIL_S = 3.0
DT = 0.1  # track rate
DISP_W, DISP_H = 960, 540


def short(rob):
    return rob.split(" ")[0]


def display_color(hex_video):
    """Measured on-video color, value-lifted so it stays legible on white."""
    rgb = np.array([int(hex_video.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
    hsv = cv2.cvtColor(rgb.reshape(1, 1, 3), cv2.COLOR_RGB2HSV)[0, 0].astype(int)
    hsv[2] = max(hsv[2], 150)
    hsv[1] = min(max(hsv[1], 90), 230)
    r, g, b = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0]
    return f"#{r:02x}{g:02x}{b:02x}"


def robot_colors():
    path = ROOT / "rigs/vej02_robot_colors.json"
    if not path.exists():
        return dict(FALLBACK)
    meas = json.loads(path.read_text())
    cols = dict(FALLBACK)
    cols.update({rob: display_color(v["hex"]) for rob, v in meas.items()})
    return cols


def orientation_samples(n, para, fps, t0):
    """robot -> [(t_ref, world cylinder-axis unit vector)] from rod-camera tag PnP.

    tag16h5 sits on the cylinder side (its y axis runs along the cylinder);
    tag25h9 is the underside tag (its normal is the axis). Planar PnP has a
    two-fold tilt ambiguity: when the two IPPE solutions are close in
    reprojection error, the one continuous with the robot's previous fix wins.
    """
    rig = json.loads((ROOT / "rigs/vej02_rig_solution.json").read_text())
    f = rig["lens"]["f"]
    K = np.array([[f, 0, 1920], [0, f, 1080], [0, 0, 1.0]])
    D = np.array([rig["lens"]["k1"], rig["lens"]["k2"], 0, 0, 0.0])
    geo = json.loads((ROOT / "rigs/2026-10-15_arena.json").read_text())["robots"]
    objp = {"tag16h5": np.float64(tag_object_points(
                "tag16h5", geo["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points(
                "tag25h9", 0, geo["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    per = defaultdict(list)
    for cam in RODS:
        R_wc = np.array(rig["halves"][para["half"]]["cameras"][cam]["R"])
        start_s = para["cameras"][cam]["start_s"]
        base = ROOT / f"output/vej02_para/p{n:02d}_{cam}"
        det = next((d / "detections.csv" for d in sorted(base.iterdir())
                    if (d / "detections.csv").exists()), None) if base.exists() else None
        if det is None:
            continue
        last = {}
        for r in csv.DictReader(open(det)):
            if int(r["hamming"]) != 0 or float(r["side_px"]) < 18 \
                    or float(r["decision_margin"]) < 25:
                continue
            fam = r["family"]
            corners = np.float64(json.loads(r["corners"])).reshape(-1, 1, 2)
            try:
                n_sol, rvs, _, errs = cv2.solvePnPGeneric(
                    objp[fam], corners, K, D, flags=cv2.SOLVEPNP_IPPE)
            except cv2.error:
                continue
            if n_sol == 0:
                continue
            cands = []
            for rv, err in zip(rvs, np.ravel(errs)):
                R_tc, _ = cv2.Rodrigues(rv)
                a = R_wc.T @ (R_tc[:, 1] if fam == "tag16h5" else R_tc[:, 2])
                cands.append((float(err), a / np.linalg.norm(a)))
            t_ref = t0 + int(r["frame"]) / fps - start_s
            prev = last.get(r["name"])
            if len(cands) > 1 and cands[1][0] < 1.6 * cands[0][0] \
                    and prev is not None and t_ref - prev[0] < 1.0:
                a_w = max(cands, key=lambda c: abs(float(np.dot(c[1], prev[1]))))[1]
            else:
                a_w = cands[0][1]
            last[r["name"]] = (t_ref, a_w)
            per[r["name"]].append((t_ref, a_w))
    return {rob: sorted(v, key=lambda x: x[0]) for rob, v in per.items()}


class AttitudeTrack:
    """Smoothed cylinder-axis direction over time from sparse, noisy PnP fixes."""

    GRID, WIN, TOL = 0.2, 0.4, 50.0

    def __init__(self, samples):
        ts = np.array([t for t, _ in samples])
        A = np.array([a for _, a in samples])
        self.t, self.a = [], []
        for g in np.arange(ts[0], ts[-1] + 1e-9, self.GRID):
            m = np.abs(ts - g) <= self.WIN
            if not m.any():
                continue
            sub = A[m].copy()
            ref = sub[np.argmin(np.abs(ts[m] - g))]
            sub[sub @ ref < 0] *= -1
            ang = np.degrees(np.arccos(np.clip(sub @ ref, -1, 1)))
            mean = sub[ang < self.TOL].mean(0)
            self.t.append(g)
            self.a.append(mean / np.linalg.norm(mean))
        self.t = np.array(self.t)
        self.a = np.array(self.a)
        for i in range(1, len(self.a)):  # sign continuity along the track
            if self.a[i] @ self.a[i - 1] < 0:
                self.a[i] *= -1
        self.n_fixes = len(samples)

    def axis(self, t):
        """Great-circle (slerp) interpolation; held flat beyond the data."""
        if t <= self.t[0]:
            return self.a[0]
        if t >= self.t[-1]:
            return self.a[-1]
        i = int(np.searchsorted(self.t, t))
        a0, a1 = self.a[i - 1], self.a[i]
        u = (t - self.t[i - 1]) / (self.t[i] - self.t[i - 1])
        th = np.arccos(np.clip(a0 @ a1, -1, 1))
        if th < 1e-6:
            return a0
        v = (np.sin((1 - u) * th) * a0 + np.sin(u * th) * a1) / np.sin(th)
        return v / np.linalg.norm(v)

    def rate_deg_s(self, t0=None, t1=None):
        """Median axis-tumble rate, restricted to [t0, t1] (the 0g window)."""
        m = np.ones(len(self.t), bool)
        if t0 is not None:
            m &= self.t >= t0
        if t1 is not None:
            m &= self.t <= t1
        tt, aa = self.t[m], self.a[m]
        if len(tt) < 2:
            return None
        dots = np.clip(np.abs(np.einsum("ij,ij->i", aa[:-1], aa[1:])), -1, 1)
        return float(np.median(np.degrees(np.arccos(dots)) / np.diff(tt)))


def load(n, camera):
    table = json.loads((ROOT / "rigs/vej02_parabolas.json").read_text())
    para = next(p for p in table["parabolas"] if p["parabola"] == n)
    fps = table["fps"]
    win = para["cameras"][camera]

    tracks = defaultdict(dict)  # robot -> tick -> (point, tier)
    for r in csv.DictReader(open(ROOT / f"tracks/vej02_tracks/p{n:02d}.csv")):
        p = np.array([float(r["x_m"]), float(r["y_m"]), float(r["z_m"])]) + OFFSET
        tracks[r["robot"]][round(float(r["t_ref_s"]) / DT)] = (p, r.get("tier", "trusted"))

    stem = Path(win["file"]).stem
    boxes = defaultdict(list)  # camera frame -> [(robot, x0,y0,x1,y1)]
    seg = ROOT / f"output/vej02_dense/p{n:02d}_{camera}" / stem / "robots.csv"
    if seg.exists():
        for r in csv.DictReader(open(seg)):
            boxes[int(r["frame"])].append(
                (r["robot"], int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"])))

    rig = json.loads((ROOT / "rigs/vej02_rig_solution.json").read_text())
    cams = {c: (np.array(v["position_w"]) + OFFSET, np.array(v["R"]))
            for c, v in rig["halves"][para["half"]]["cameras"].items()}
    em = json.loads((ROOT / "tracks/error_model.json").read_text())
    att = {rob: AttitudeTrack(s)
           for rob, s in orientation_samples(n, para, fps, para["ref_start_s"]).items() if s}
    video = FOOTAGE / FOLDERS[camera] / win["file"]
    return para, fps, video, tracks, boxes, cams, em, att


class FlightReplay:
    def __init__(self, n, para, fps, video, tracks, boxes, cams, em, att,
                 camera="blue_rod", pre_s=12.0, post_s=8.0):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.n, self.fps, self.video, self.camera = n, fps, video, camera
        self.tracks, self.boxes, self.cams, self.att = tracks, boxes, cams, att
        self.colors = robot_colors()
        self.e_pair = em["failure_set"]["e_pair_m"]
        self.d_min = em["failure_set"]["d_min_m"]
        self.t0, self.t1 = para["ref_start_s"], para["ref_end_s"]
        # one parabola end to end: hyper-g pull-up, 0g, hyper-g pull-out
        self.tstart, self.tend = self.t0 - pre_s, self.t1 + post_s
        # camera-local time = t_ref + t_off (0 for blue_rod, the sync reference)
        self.t_off = para["cameras"][camera]["start_s"] - self.t0
        self.ticks = list(range(round(self.tstart / DT), round(self.tend / DT) + 1))
        self.frame_step = round(fps * DT)
        # the segmentation runs on the camera's own stride-5 grid, which the
        # ms-level sync offset shifts off our replay grid: snap to the nearest
        # segmented frame within 3 frames (60 ms)
        # bridge gaps <= 3 s between track fixes by linear interpolation (0g
        # drift is near-ballistic); interpolated instants draw translucent
        self.dense = {}
        for rob, pts in tracks.items():
            fixes = sorted(pts)
            d = {}
            for tt in self.ticks:
                if tt in pts:
                    p, tier = pts[tt]
                    d[tt] = (p, tier, False)
                    continue
                i = np.searchsorted(fixes, tt)
                if 0 < i < len(fixes) and fixes[i] - fixes[i - 1] <= 30:
                    a, b = fixes[i - 1], fixes[i]
                    u = (tt - a) / (b - a)
                    (pa, ta), (pb, tb) = pts[a], pts[b]
                    tier = ta if ta == tb or u < 0.5 else tb
                    d[tt] = ((1 - u) * pa + u * pb, tier, True)
            self.dense[rob] = d
        seg = sorted(boxes)
        self.frame_boxes = {}
        if seg:
            import bisect
            for tt in self.ticks:
                f = round((tt * DT + self.t_off) * fps)
                i = bisect.bisect_left(seg, f)
                near = min((c for c in seg[max(0, i - 1):i + 2]), key=lambda c: abs(c - f),
                           default=None)
                if near is not None and abs(near - f) <= 3:
                    self.frame_boxes[f] = boxes[near]

        self.fig = plt.figure(figsize=(15.5, 7.8))
        place = "top rod" if camera in RODS else "floor"
        self.fig.text(0.015, 0.975,
                      f"VEJ02 flight, parabola {n:02d} — {camera} ({place} camera) footage "
                      f"and the fused 3D reconstruction", fontsize=13, color=INK, va="top",
                      fontweight="bold")
        self.ax_fp = self.fig.add_axes([0.035, 0.80, 0.945, 0.13])
        self.ax_img = self.fig.add_axes([0.012, 0.175, 0.49, 0.56])
        self.ax3 = self.fig.add_axes([0.505, 0.035, 0.49, 0.72], projection="3d")
        self.txt = self.fig.text(0.02, 0.158, "", va="top", family="monospace",
                                 fontsize=8.5, color=INK)
        self.fig.text(0.985, 0.018,
                      f"arena-box frame (z = 0 is the -z net) — cylinders {DRAW_SCALE:.1f}× true "
                      f"robot size, attitude from tag fixes, translucent = interpolated gap ≤ 3 s\n"
                      f"halo: tier error (trusted ±{self.e_pair['trusted'] / 2:.3f} m, "
                      f"low-trust ±{self.e_pair['low_trust'] / 2:.3f} m)",
                      ha="right", fontsize=7.5, color=MUTED)
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 14), np.linspace(0, np.pi, 8))
        self.sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
        th = np.linspace(0, 2 * np.pi, 25)
        self.cyl_th = np.stack([np.cos(th), np.sin(th)])  # unit circle, reused per frame
        self.view = (16, -55)
        self._legend_done = False

    @staticmethod
    def hex(h):
        h = h.lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]

    # ---- flight-profile band -------------------------------------------------
    def profile_h(self, t):
        """Altitude (0..1) along this parabola at replay time t."""
        t = np.asarray(t, float)
        h = np.zeros_like(t)
        up = (t >= self.tstart) & (t < self.t0)
        h[up] = 0.52 * ((t[up] - self.tstart) / (self.t0 - self.tstart)) ** 2
        mid = (t >= self.t0) & (t <= self.t1)
        tm = (self.t0 + self.t1) / 2
        h[mid] = 1.0 - 0.48 * ((t[mid] - tm) / ((self.t1 - self.t0) / 2)) ** 2
        dn = t > self.t1
        h[dn] = 0.52 * np.clip((self.tend - t[dn]) / max(self.tend - self.t1, 1e-9), 0, 1) ** 2
        return h

    def phase(self, t):
        if t < self.t0:
            return "hyper-g pull-up"
        if t <= self.t1:
            return "microgravity"
        return "hyper-g pull-out"

    def draw_flightpath(self, t):
        ax = self.ax_fp
        ax.cla()
        ax.set_axis_off()
        tt = np.linspace(self.tstart, self.tend, 240)
        hh = self.profile_h(tt)
        ax.axvspan(self.t0, self.t1, color=ZEROG_BAND, alpha=0.8, zorder=0)
        for lo, hi, col, lw in ((self.tstart, self.t0, WARN, 2.2),
                                (self.t0, self.t1, INK, 2.8),
                                (self.t1, self.tend, WARN, 2.2)):
            m = (tt >= lo) & (tt <= hi)
            ax.plot(tt[m], hh[m], color=col, lw=lw, solid_capstyle="round")
        ax.plot([t], self.profile_h([t]), "o", ms=11, color=DANGER, zorder=6,
                markeredgecolor="white", markeredgewidth=1.5)
        ymid = 0.42
        ax.text((self.tstart + self.t0) / 2, ymid, "~1.8 g\npull-up", ha="center",
                fontsize=9, color=WARN, fontweight="bold")
        ax.text((self.t0 + self.t1) / 2, ymid, f"0 g — {self.t1 - self.t0:.0f} s free fall",
                ha="center", fontsize=11, color=INK, fontweight="bold")
        ax.text((self.t1 + self.tend) / 2, ymid, "~1.8 g\npull-out", ha="center",
                fontsize=9, color=WARN, fontweight="bold")
        for x, lab in ((self.t0, "injection"), (self.t1, "recovery")):
            ax.axvline(x, color=MUTED, lw=0.8, ls=":", zorder=1)
            ax.text(x, -0.22, f"{lab}\nt_ref {x:.0f} s", ha="center", va="top",
                    fontsize=8, color=MUTED)
        # 16-dot strip: where this parabola sits in the flight
        for i in range(16):
            x = self.tstart + (0.015 + 0.012 * i) * (self.tend - self.tstart)
            ax.plot([x], [1.28], "o", ms=5.5 if i == self.n else 4,
                    color=DANGER if i == self.n else MUTED,
                    alpha=1.0 if i == self.n else (0.55 if i < self.n else 0.25),
                    clip_on=False)
        ax.text(self.tstart + 0.015 * (self.tend - self.tstart), 1.52,
                f"p{self.n:02d} — {self.n + 1}th of 16 parabolas" if self.n + 1 > 3 else
                f"p{self.n:02d} — {('1st', '2nd', '3rd')[self.n]} of 16 parabolas",
                fontsize=8.5, color=MUTED, va="bottom")
        ax.set_xlim(self.tstart - 0.01 * (self.tend - self.tstart), self.tend)
        ax.set_ylim(-0.45, 1.45)
        return self.phase(t)

    # ---- 3D pieces -----------------------------------------------------------
    def draw_cylinder(self, ax, p, axis, col, alpha=0.95):
        """True-size tumblenaut cylinder at centre p with the given axis."""
        a = axis / np.linalg.norm(axis)
        u = np.cross(a, [0.0, 0.0, 1.0])
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(a, [0.0, 1.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        ring = DRAW_SCALE * ROBOT_R * (np.outer(u, self.cyl_th[0])
                                       + np.outer(v, self.cyl_th[1]))  # 3 x 25
        half = (DRAW_SCALE * ROBOT_H / 2) * a
        side = p[:, None, None] + ring[:, None, :] + np.stack([-half, half]).T[:, :, None]
        ax.plot_surface(*side, color=col, alpha=alpha, linewidth=0, shade=True)
        for s, cap_col in ((1, "white"), (-1, "#2b2b2b")):
            rr = np.linspace(0, 1, 2)
            disk = p[:, None, None] + s * half[:, None, None] + rr[None, :, None] * ring[:, None, :]
            ax.plot_surface(*disk, color=cap_col, alpha=alpha, linewidth=0, shade=False)

    def draw_camera(self, ax, name, pos, R):
        """Small frustum: apex at the camera, opening along its optical axis."""
        active = name == self.camera
        rod = name in RODS
        col = INK if active else MUTED
        d, xw, yw = R[2], R[0], R[1]  # world directions of cam z (optical), x, y
        base = pos + 0.30 * d
        corners = [base + sx * 0.13 * xw + sy * 0.08 * yw
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for c in corners:
            ax.plot(*zip(pos, c), color=col, lw=1.4 if active else 0.9,
                    alpha=0.9 if active else 0.55)
        loop = corners + [corners[0]]
        ax.plot(*zip(*loop), color=col, lw=1.4 if active else 0.9,
                alpha=0.9 if active else 0.55)
        ax.scatter(*pos, marker="s", s=42, color=col if rod else "white",
                   edgecolors=col, linewidths=1.2, depthshade=False)
        ax.text(*(pos + np.array([0, 0, 0.13])), name, fontsize=7.5, color=col,
                ha="center", fontweight="bold" if active else "normal")

    def annotate(self, img, fidx):
        img = img.copy()
        for rob, x0, y0, x1, y1 in self.frame_boxes.get(fidx, []):
            col = tuple(int(self.hex(self.colors.get(rob, INK))[i]) for i in (2, 1, 0))
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 10)
            cv2.putText(img, short(rob), (x0 - 10, y0 - 25), cv2.FONT_HERSHEY_SIMPLEX,
                        2.2, col, 7, cv2.LINE_AA)
        return cv2.resize(img, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA)

    def draw(self, k, img_bgr, azim=None):
        t = self.ticks[k] * DT
        phase = self.draw_flightpath(t)
        if phase == "microgravity":
            when = f"{t - self.t0:4.1f} s into 0g"
        elif phase == "hyper-g pull-up":
            when = f"injection in {self.t0 - t:.1f} s"
        else:
            when = f"{t - self.t1:.1f} s after recovery"
        self.ax_img.cla()
        self.ax_img.imshow(img_bgr[:, :, ::-1])
        self.ax_img.set_axis_off()
        self.ax_img.set_title(f"{self.camera} camera   t_ref = {t:6.1f} s   "
                              f"{phase}: {when}", fontsize=11, color=INK)

        ax = self.ax3
        try:
            elev, az = ax.elev, ax.azim
        except AttributeError:
            elev, az = self.view
        ax.cla()
        X, Y, Z = BOX
        for zz in (0, Z):
            ax.plot([0, X, X, 0, 0], [0, 0, Y, Y, 0], zz, color=MUTED, lw=0.8, alpha=0.6)
        for cx, cy in ((0, 0), (X, 0), (X, Y), (0, Y)):
            ax.plot([cx, cx], [cy, cy], [0, Z], color=MUTED, lw=0.8, alpha=0.6)
        xx, yy = np.meshgrid([0, X], [0, Y])
        ax.plot_surface(xx, yy, np.zeros_like(xx), color=MUTED, alpha=0.10, linewidth=0, shade=False)
        ax.text(X / 2, Y / 2, -0.16, "net", fontsize=8, color=MUTED, ha="center")
        for cam, (pos, R) in self.cams.items():
            self.draw_camera(ax, cam, pos, R)

        now = {}
        for rob, d in self.dense.items():
            fix = d.get(self.ticks[k])
            if fix is not None:
                now[rob] = fix
            trail = np.array([d[tt][0] for tt in self.ticks[max(0, k - int(TRAIL_S / DT)):k + 1]
                              if tt in d])
            if len(trail) > 1:
                ax.plot(*trail.T, color=self.colors.get(rob, INK), lw=1.4, alpha=0.5)
        tumbles = []
        for rob, (p, tier, interp) in sorted(now.items()):
            col = self.colors.get(rob, INK)
            tr = self.att.get(rob)
            axis = tr.axis(t) if tr is not None else np.array([0.0, 0.0, 1.0])
            self.draw_cylinder(ax, p, axis, col, alpha=0.5 if interp else 0.95)
            R = ROBOT_R + self.e_pair[tier] / 2
            ax.plot_surface(*(p[:, None, None] + R * self.sphere), color=col,
                            alpha=0.10 if tier == "trusted" else 0.06, linewidth=0, shade=False)
            ax.text(*(p + [0, 0, R + 0.09]),
                    short(rob) + ("" if tier == "trusted" else " (low trust)"),
                    fontsize=9, color=INK, ha="center", fontweight="bold")
            rate = tr.rate_deg_s(self.t0, self.t1) if tr is not None else None
            if rate is not None:
                tumbles.append(f"{short(rob)} 0g tumble ~{rate:3.0f} deg/s "
                               f"({tr.n_fixes} attitude fixes)")
        lines = []
        for a, b in combinations(sorted(now), 2):
            (pa, ta, _), (pb, tb, _) = now[a], now[b]
            d = float(np.linalg.norm(pa - pb))
            bound = self.d_min + max(self.e_pair[ta], self.e_pair[tb])
            col = DANGER if d < bound else (WARN if d < 0.5 else MUTED)
            ax.plot(*zip(pa, pb), color=col, lw=2.5 if col != MUTED else 1.0)
            ax.text(*((pa + pb) / 2), f"{d:.2f} m", fontsize=8, color=col)
            lines.append(f"{short(a)} - {short(b)}: {d:5.2f} m"
                         + ("   within d_min + error bound" if col == DANGER else ""))
        ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
        ax.grid(False)
        ax.set_box_aspect(BOX)
        ax.set_xlabel("x (m)", fontsize=8, color=MUTED)
        ax.set_ylabel("y (m)", fontsize=8, color=MUTED)
        ax.set_zlabel("z (m)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)
        ax.view_init(elev=elev, azim=azim if azim is not None else az)
        n_fix = sum(1 for _, _, i in now.values() if not i)
        n_int = len(now) - n_fix
        ax.set_title(f"3D reconstruction ({n_fix} fixed"
                     + (f", {n_int} interpolated)" if n_int else ")"),
                     fontsize=11, color=INK)
        if not self._legend_done:
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            self.fig.legend(handles=[
                Patch(facecolor="#888", edgecolor="none",
                      label="tumblenaut: cylinder, video color, tag attitude"),
                Line2D([], [], color=INK, marker="s", ms=7, lw=1.2,
                       label="fixed camera (filled: rod pair, top)"),
                Line2D([], [], color=MUTED, marker="s", ms=7, lw=1.2, mfc="white",
                       label="fixed camera (open: floor)"),
                Line2D([], [], color=MUTED, lw=1.4, alpha=0.6, label="trail (3 s)"),
                Line2D([], [], color=DANGER, lw=2.0, label="pair distance in the failure set"),
            ], loc="lower left", bbox_to_anchor=(0.345, 0.008), fontsize=7.5,
                frameon=False, ncol=1, handlelength=1.6, labelspacing=0.35)
            self._legend_done = True
        seen = ", ".join(short(r) for r in sorted(now)) or "none"
        self.txt.set_text(f"robots fixed at this instant: {seen}\n"
                          + "\n".join(lines + tumbles))

    def frames(self):
        """(k, annotated display frame) per replay tick, decoded sequentially."""
        targets = {round((tt * DT + self.t_off) * self.fps): k
                   for k, tt in enumerate(self.ticks)}
        start = max(min(targets), 0)
        for fidx, img in video_io.frames(str(self.video), color=True, start_frame=start):
            if fidx > max(targets):
                break
            if fidx in targets:
                yield targets[fidx], self.annotate(img, fidx)

    def interactive(self):
        from matplotlib.widgets import Button, Slider
        from tqdm import tqdm
        imgs = [None] * len(self.ticks)
        for k, img in tqdm(self.frames(), total=len(imgs), desc="loading video", unit="fr"):
            imgs[k] = img
        blank = np.full((DISP_H, DISP_W, 3), 230, np.uint8)
        sax = self.fig.add_axes([0.62, 0.012, 0.30, 0.02])
        slider = Slider(sax, "time", 0, len(imgs) - 1, valinit=0, valstep=1)
        slider.valtext.set_visible(False)
        bax = self.fig.add_axes([0.53, 0.008, 0.06, 0.03])
        btn = Button(bax, "Play")
        state = {"k": 0, "playing": False}
        timer = self.fig.canvas.new_timer(interval=int(1000 * DT))

        def tick():
            if state["playing"]:
                slider.set_val((state["k"] + 1) % len(imgs))

        def on_slide(v):
            state["k"] = int(v)
            self.draw(state["k"], imgs[state["k"]] if imgs[state["k"]] is not None else blank)
            self.fig.canvas.draw_idle()

        def on_play(_):
            state["playing"] = not state["playing"]
            btn.label.set_text("Pause" if state["playing"] else "Play")
            (timer.start if state["playing"] else timer.stop)()

        timer.add_callback(tick)
        slider.on_changed(on_slide)
        btn.on_clicked(on_play)
        on_slide(0)
        self._keep = (slider, btn, timer)
        self.plt.show()

    def save(self, path, orbit_deg_per_s=4.0):
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        writer = video_io.H264Writer(path, 1 / DT, (w, h))
        n = len(self.ticks)
        for k, img in self.frames():
            self.draw(k, img, azim=self.view[1] + orbit_deg_per_s * k * DT)
            self.fig.canvas.draw()
            writer.write(np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3][:, :, ::-1])
            if k % 10 == 0 or k == n - 1:
                print(f"[{k + 1}/{n}] t_ref {self.ticks[k] * DT:.1f} s", flush=True)
        writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabola", type=int, default=7)
    ap.add_argument("--camera", default="blue_rod", choices=sorted(FOLDERS))
    ap.add_argument("--pre-s", type=float, default=12.0,
                    help="hyper-g pull-up seconds shown before injection")
    ap.add_argument("--post-s", type=float, default=8.0,
                    help="pull-out seconds shown after recovery")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    para, fps, video, tracks, boxes, cams, em, att = load(args.parabola, args.camera)
    if not video.exists():
        sys.exit(f"footage not found: {video}")
    rr = FlightReplay(args.parabola, para, fps, video, tracks, boxes, cams, em, att,
                      camera=args.camera, pre_s=args.pre_s, post_s=args.post_s)
    if args.save:
        rr.save(args.save)
        print(f"wrote {args.save}")
    else:
        rr.interactive()


if __name__ == "__main__":
    main()
