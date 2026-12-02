"""VEJ02 flight footage next to the world-frame 3D reconstruction, in matplotlib.

Each video covers one parabola end to end: hyper-g pull-up (robots held, the
injection countdown running), the microgravity window, and the hyper-g
pull-out after recovery (--pre-s/--post-s set the padding). The flight-profile
inset mirrors this: amber = hyper-g phases, dark = 0g over the top.

Left: the synced video of any of the five cameras (--camera, default
blue_rod), robots outlined from the dense segmentation (output/vej02_dense).
Right: the triangulated two-tier tracks (tracks/vej02_tracks) in arena-box
coordinates, with:
  arena box + net          the -z net face at z = 0
  sphere                   robot centre with its tier's error bound
                           (trusted +-0.068 m, low-trust +-0.225 m)
  trail                    last 3 s
  pair line + label        robot-robot distance; red within d_min + e_pair,
                           amber under 0.5 m
  cameras                  all five: rod cams filled, floor (polka) cams open;
                           the one being shown is bold

Unlike sim/real3d.py (single camera, camera-relative), positions here are the
fused blue_rod x pink_rod triangulation in one world frame.

Usage:
    python sim/flight3d.py --parabola 7 --show
    python sim/flight3d.py --parabola 7 --save sim/out/flight3d_p07.mp4
    python sim/flight3d.py --parabola 8 --camera blue_polka --save ...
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

FOOTAGE = Path("/Users/sonalbhatia/Desktop/tumblenauts/Nov26ZeroG/DJICameras_RawVideos")
FOLDERS = {"blue_rod": "Blue", "pink_rod": "Pink", "blue_polka": "BluePolka",
           "pink_polka": "PinkPolka", "black_polka": "BlackPolka"}
RODS = ("blue_rod", "pink_rod")
COLORS = {"Pembroke (Z3)": "#2a78d6", "Wakanda (Z4)": "#eb6834", "Dora (Z5)": "#1baf7a",
          "Barbie (Z6)": "#c98500", "Midnight (Z1)": "#d55181", "Sunset (Z7)": "#008300",
          "Mermaid (Z10)": "#6250d6", "Frozen (Z9)": "#e34948"}
DANGER, WARN, INK, MUTED = "#C8323F", "#C98A00", "#16202B", "#5A6878"
OFFSET = np.array([0.35, 2.00, 0.20])  # world -> box frame (same as safety/replay_flight.py)
BOX = (2.30, 2.00, 2.20)
TRAIL_S = 3.0
DT = 0.1  # track rate
DISP_W, DISP_H = 960, 540


def short(rob):
    return rob.split(" ")[0]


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
    cams = {c: np.array(v["position_w"]) + OFFSET
            for c, v in rig["halves"][para["half"]]["cameras"].items()}
    em = json.loads((ROOT / "tracks/error_model.json").read_text())
    video = FOOTAGE / FOLDERS[camera] / win["file"]
    return para, fps, video, tracks, boxes, cams, em


class FlightReplay:
    def __init__(self, n, para, fps, video, tracks, boxes, cams, em, camera="blue_rod",
                 pre_s=12.0, post_s=8.0):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.n, self.fps, self.video, self.camera = n, fps, video, camera
        self.tracks, self.boxes, self.cams = tracks, boxes, cams
        self.e_pair = em["failure_set"]["e_pair_m"]
        self.d_min = em["failure_set"]["d_min_m"]
        self.radius = 0.0451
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

        self.fig = plt.figure(figsize=(15, 6.6))
        self.ax_img = self.fig.add_axes([0.01, 0.17, 0.50, 0.70])
        self.ax3 = self.fig.add_axes([0.53, 0.10, 0.45, 0.80], projection="3d")
        self.ax_fp = self.fig.add_axes([0.015, 0.885, 0.315, 0.085])
        self.txt = self.fig.text(0.02, 0.135, "", va="top", family="monospace", fontsize=9, color=INK)
        self.fig.suptitle(f"VEJ02 flight, parabola {n:02d}: {camera} footage and the fused "
                          f"3D reconstruction", fontsize=13, color=INK, y=0.975, x=0.62)
        self.fig.text(0.755, 0.025,
                      f"arena-box frame (z = 0 is the -z net); spheres: robot radius + tier error "
                      f"(trusted ±{self.e_pair['trusted'] / 2:.3f} m, "
                      f"low-trust ±{self.e_pair['low_trust'] / 2:.3f} m)",
                      ha="center", fontsize=8, color=MUTED)
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 14), np.linspace(0, np.pi, 8))
        self.sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
        self.view = (16, -55)

    @staticmethod
    def hex(h):
        h = h.lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]

    # One parabola's altitude profile over u in [0,1]: level flight, hyper-g
    # pull-up (u 0.1-0.3), microgravity over the top (0.3-0.7), hyper-g
    # pull-out (0.7-0.9), level again.
    H0 = 0.45

    @classmethod
    def profile(cls, u):
        u = np.asarray(u, float)
        h = np.zeros_like(u)
        climb = (u >= 0.1) & (u < 0.3)
        h[climb] = cls.H0 * ((u[climb] - 0.1) / 0.2) ** 2
        top = (u >= 0.3) & (u <= 0.7)
        h[top] = 1 - (1 - cls.H0) / 0.04 * (u[top] - 0.5) ** 2
        dive = (u > 0.7) & (u <= 0.9)
        h[dive] = cls.H0 * ((0.9 - u[dive]) / 0.2) ** 2
        return h

    def phase_u(self, t):
        """Position along the profile and the phase name at replay time t."""
        if t < self.t0:
            f = (t - self.tstart) / max(self.t0 - self.tstart, 1e-9)
            return 0.1 + 0.2 * min(max(f, 0.0), 1.0), "hyper-g pull-up"
        if t <= self.t1:
            return 0.3 + 0.4 * (t - self.t0) / (self.t1 - self.t0), "microgravity"
        f = (t - self.t1) / max(self.tend - self.t1, 1e-9)
        return 0.7 + 0.2 * min(max(f, 0.0), 1.0), "hyper-g pull-out"

    def draw_flightpath(self, t):
        """Where we are on the flight: 16 full parabola cycles, a marker on this one."""
        ax = self.ax_fp
        ax.cla()
        ax.set_axis_off()
        u = np.linspace(0, 1, 60)
        h = self.profile(u)
        for i in range(16):
            if i == self.n:
                for lo, hi, col, lw in ((0.0, 0.3, WARN, 1.6), (0.3, 0.7, INK, 2.0),
                                        (0.7, 1.0, WARN, 1.6)):
                    m = (u >= lo) & (u <= hi)
                    ax.plot(i + u[m], h[m], color=col, lw=lw)
            else:
                ax.plot(i + u, h, color=MUTED, lw=1.0,
                        alpha=0.5 if i < self.n else 0.2)
        uu, phase = self.phase_u(t)
        ax.plot([self.n + uu], self.profile([uu]), "o", ms=6, color=DANGER, zorder=5)
        ax.text(0, 1.45, f"flight profile: p{self.n:02d} of p00-p15   "
                f"(amber: hyper-g, dark: 0g)", fontsize=8, color=MUTED, va="bottom")
        ax.set_xlim(-0.3, 16.3)
        ax.set_ylim(-0.2, 1.95)
        return phase

    def annotate(self, img, fidx):
        img = img.copy()
        for rob, x0, y0, x1, y1 in self.frame_boxes.get(fidx, []):
            col = tuple(int(self.hex(COLORS.get(rob, INK))[i]) for i in (2, 1, 0))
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
        for cam, p in self.cams.items():
            rod = cam in RODS
            ax.scatter(*p, marker="s", s=50 if rod else 36, color=INK if rod else "none",
                       edgecolors=INK if rod else MUTED, linewidths=1.2)
            ax.text(*(p + [0, 0, 0.12]), cam, fontsize=7,
                    color=INK if cam == self.camera else MUTED, ha="center",
                    fontweight="bold" if cam == self.camera else "normal")

        now = {}
        for rob, pts in self.tracks.items():
            fix = pts.get(self.ticks[k])
            if fix is not None:
                now[rob] = fix
            trail = np.array([pts[tt][0] for tt in self.ticks[max(0, k - int(TRAIL_S / DT)):k + 1]
                              if tt in pts])
            if len(trail) > 1:
                ax.plot(*trail.T, color=COLORS.get(rob, INK), lw=1.4, alpha=0.5)
        for rob, (p, tier) in now.items():
            col = COLORS.get(rob, INK)
            R = self.radius + self.e_pair[tier] / 2
            ax.plot_surface(*(p[:, None, None] + R * self.sphere), color=col,
                            alpha=0.15 if tier == "trusted" else 0.08, linewidth=0, shade=False)
            ax.scatter(*p, s=90, color=col, edgecolors="white", linewidths=0.8, depthshade=False)
            ax.text(*(p + [0, 0, R + 0.07]),
                    short(rob) + ("" if tier == "trusted" else " (low trust)"),
                    fontsize=8, color=INK, ha="center")
        lines = []
        for a, b in combinations(sorted(now), 2):
            (pa, ta), (pb, tb) = now[a], now[b]
            d = float(np.linalg.norm(pa - pb))
            bound = self.d_min + max(self.e_pair[ta], self.e_pair[tb])
            col = DANGER if d < bound else (WARN if d < 0.5 else MUTED)
            ax.plot(*zip(pa, pb), color=col, lw=2.5 if col != MUTED else 1.0)
            ax.text(*((pa + pb) / 2), f"{d:.2f} m", fontsize=8, color=col)
            lines.append(f"{short(a)} - {short(b)}: {d:5.2f} m"
                         + ("   within d_min + error bound" if col == DANGER else ""))
        ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
        ax.set_box_aspect(BOX)
        ax.set_xlabel("x (m)", fontsize=8, color=MUTED)
        ax.set_ylabel("y (m)", fontsize=8, color=MUTED)
        ax.set_zlabel("z (m)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)
        ax.view_init(elev=elev, azim=azim if azim is not None else az)
        ax.set_title(f"3D reconstruction ({len(now)} robot{'s' if len(now) != 1 else ''} fixed)",
                     fontsize=11, color=INK)
        seen = ", ".join(short(r) for r in sorted(now)) or "none"
        self.txt.set_text(f"robots fixed at this instant: {seen}\n"
                          + ("\n".join(lines) if lines else
                             "pair distance needs two robots fixed at the same instant"))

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
        sax = self.fig.add_axes([0.62, 0.035, 0.30, 0.025])
        slider = Slider(sax, "time", 0, len(imgs) - 1, valinit=0, valstep=1)
        slider.valtext.set_visible(False)
        bax = self.fig.add_axes([0.53, 0.025, 0.06, 0.045])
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
    para, fps, video, tracks, boxes, cams, em = load(args.parabola, args.camera)
    if not video.exists():
        sys.exit(f"footage not found: {video}")
    rr = FlightReplay(args.parabola, para, fps, video, tracks, boxes, cams, em,
                      camera=args.camera, pre_s=args.pre_s, post_s=args.post_s)
    if args.save:
        rr.save(args.save)
        print(f"wrote {args.save}")
    else:
        rr.interactive()


if __name__ == "__main__":
    main()
