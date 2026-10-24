"""Real footage next to its 3D reconstruction, in matplotlib.

Left: a synced arena camera video with the detected tags outlined.
Right: where that camera places each robot in 3D, in the camera's own metric
frame (tag pose from the measured tag size and the lens model in
tracks/error_model.json), with:
  camera + field of view    at the origin
  sphere                    robot centre with the camera tier's error bound
  trail                     last 3 s
  pair line + label         robot-robot distance; red when it is within
                            d_min + error bound, amber under 0.5 m

Positions are relative to the camera because the five cameras are not yet
placed in one arena frame; robot-robot distances do not depend on that.

Usage:
    python sim/real3d.py --show                                    # interactive window
    python sim/real3d.py --save sim/out/real3d_blue_rod.mp4        # video
    python sim/real3d.py --camera pink_rod --start-s 478 --show
"""

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tracks"))
import video_io  # noqa: E402
import relative_tracks as rt  # noqa: E402
from calibrate_from_tags import tag_object_points  # noqa: E402

COLORS = {"Robot A (tags 0-2)": "#3B4756", "Robot B (tags 3-5)": "#D23C8C", "Robot 7": "#E46E22"}
SHORT = {"Robot A (tags 0-2)": "Robot A", "Robot B (tags 3-5)": "Robot B", "Robot 7": "Robot 7"}
DANGER, WARN, INK, MUTED = "#C8323F", "#C98A00", "#16202B", "#5A6878"
TRAIL_S = 3.0
DISP_W, DISP_H = 960, 540


def to_plot(p):
    """Camera frame (x right, y down, z forward) -> plot frame (x right, y forward, z up)."""
    p = np.asarray(p)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def load(session, camera, em, det_dir=None):
    folder = Path(det_dir) / f"{session}_{camera}" if det_dir else ROOT / "output" / f"{session}_{camera}"
    summary = json.loads((folder / "summary.json").read_text())
    robots = json.loads((ROOT / "robots.json").read_text())
    t2r = {t: r for r, tags in robots.items() for t in tags}
    rows = list(csv.DictReader(open(folder / "detections.csv")))
    counts = Counter(f"{r['family']}:{r['tag_id']}" for r in rows)
    dets, corners = [], defaultdict(list)
    for r in rows:
        k = f"{r['family']}:{r['tag_id']}"
        if k in t2r and counts[k] >= 3:
            c = np.float64(json.loads(r["corners"]))
            dets.append((int(r["frame"]), r["family"], t2r[k], c))
            corners[int(r["frame"])].append((t2r[k], c))
    rig = json.loads((ROOT / "rigs" / "2026-10-15_arena.json").read_text())["robots"]
    objp = {"tag16h5": np.float64(tag_object_points("tag16h5", rig["tag16h5_size_m"] * 1000, 0, 0, False) / 1000),
            "tag25h9": np.float64(tag_object_points("tag25h9", 0, rig["tag25h9_size_m"] * 1000, 0, False) / 1000)}
    offsets = {"tag16h5": rig["enclosure_diameter_m"] / 2, "tag25h9": rig["enclosure_height_m"] / 2}
    lens = em["lens"]
    pos = rt.robot_positions(dets, lens["f_px"], [lens["k1"], lens["k2"]], objp, offsets)
    by_frame = defaultdict(dict)
    for (f, robot), p in pos.items():
        by_frame[f][robot] = to_plot(p)
    tier = "trusted" if camera in em["tiers"]["trusted"] else "low_trust"
    return summary["video"], summary["fps"], by_frame, corners, tier, list(robots)


class RealReplay:
    def __init__(self, video, fps, by_frame, corners, tier, robot_names, em, camera, start_f, n_frames, step,
                 session="2026-09-29"):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.video, self.fps, self.by_frame, self.corners = video, fps, by_frame, corners
        self.names, self.camera = robot_names, camera
        self.frames_idx = list(range(start_f, start_f + n_frames, step))
        self.e_pair = em["failure_set"]["e_pair_m"][tier]
        self.d_min = em["failure_set"]["d_min_m"]
        self.radius = 0.0451
        self.f = em["lens"]["f_px"]
        self.tier = tier
        self.fig = plt.figure(figsize=(15, 6.6))
        self.ax_img = self.fig.add_axes([0.01, 0.17, 0.50, 0.70])
        self.ax3 = self.fig.add_axes([0.53, 0.10, 0.45, 0.80], projection="3d")
        self.txt = self.fig.text(0.02, 0.135, "", va="top", family="monospace", fontsize=9, color=INK)
        self.fig.suptitle(f"Real footage and its 3D reconstruction: {camera}, {session} session", fontsize=13,
                          color=INK, y=0.975)
        self.fig.text(0.755, 0.025, f"positions in the camera's own frame (metric, f = {self.f:.0f} px); spheres: "
                      f"{tier.replace('_', '-')} camera error bound ±{self.e_pair / 2:.3f} m",
                      ha="center", fontsize=8, color=MUTED)
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 14), np.linspace(0, np.pi, 8))
        self.sphere = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
        self.view = (18, -62)

    def annotate(self, img, fidx):
        img = img.copy()
        for robot, c in self.corners.get(fidx, []):
            col = tuple(int(self.hex(COLORS.get(robot, INK))[i]) for i in (2, 1, 0))
            cv2.polylines(img, [c.astype(np.int32)], True, col, 12)
            x, y = c.mean(0).astype(int)
            cv2.putText(img, SHORT.get(robot, robot), (x - 110, int(c[:, 1].min()) - 30), cv2.FONT_HERSHEY_SIMPLEX,
                        2.6, col, 8, cv2.LINE_AA)
        return cv2.resize(img, (DISP_W, DISP_H), interpolation=cv2.INTER_AREA)

    @staticmethod
    def hex(h):
        h = h.lstrip("#")
        return [int(h[i:i + 2], 16) for i in (0, 2, 4)]

    def draw(self, k, img_bgr, azim=None):
        fidx = self.frames_idx[k]
        t = fidx / self.fps
        self.ax_img.cla()
        self.ax_img.imshow(img_bgr[:, :, ::-1])
        self.ax_img.set_axis_off()
        self.ax_img.set_title(f"{self.camera} camera   t = {t:6.1f} s", fontsize=11, color=INK)

        ax = self.ax3
        try:
            elev, az = ax.elev, ax.azim
        except AttributeError:
            elev, az = self.view
        ax.cla()
        # camera and its field of view (short pyramid; the lens is too wide to draw to full depth)
        hx, hy, D = 1920 / self.f, 1080 / self.f, 0.6
        corners = to_plot(np.array([[sx * hx * D, sy * hy * D, D] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
        for c in corners:
            ax.plot([0, c[0]], [0, c[1]], [0, c[2]], color=MUTED, lw=0.8, alpha=0.6)
        ax.plot(*np.vstack([corners, corners[:1]]).T, color=MUTED, lw=0.8, alpha=0.6)
        ax.scatter([0], [0], [0], marker="s", s=60, color=INK)
        ax.text(0, 0, -0.12, "camera", fontsize=8, color=MUTED, ha="center")

        now = self.by_frame.get(fidx, {})
        # trails
        k0 = max(0, k - int(TRAIL_S * self.fps / max(1, self.frames_idx[1] - self.frames_idx[0] if len(self.frames_idx) > 1 else 1)))
        for robot in self.names:
            pts = np.array([self.by_frame[f][robot] for f in self.frames_idx[k0:k + 1]
                            if robot in self.by_frame.get(f, {})])
            if len(pts) > 1:
                ax.plot(*pts.T, color=COLORS.get(robot, INK), lw=1.4, alpha=0.5)
        # robots with error spheres
        R = self.radius + self.e_pair / 2
        for robot, p in now.items():
            col = COLORS.get(robot, INK)
            ax.plot_surface(*(p[:, None, None] + R * self.sphere), color=col, alpha=0.15, linewidth=0, shade=False)
            ax.scatter(*p, s=90, color=col, edgecolors="white", linewidths=0.8, depthshade=False)
            ax.text(*(p + [0, 0, 0.12]), SHORT.get(robot, robot), fontsize=8, color=INK, ha="center")
        # pair distances
        lines = []
        for a, b in combinations(sorted(now), 2):
            d = float(np.linalg.norm(now[a] - now[b]))
            col = DANGER if d < self.d_min + self.e_pair else (WARN if d < 0.5 else MUTED)
            ax.plot(*zip(now[a], now[b]), color=col, lw=2.5 if col != MUTED else 1.0)
            mid = (now[a] + now[b]) / 2
            ax.text(*mid, f"{d:.2f} m", fontsize=8, color=col)
            lines.append(f"{SHORT[a]} - {SHORT[b]}: {d:5.2f} m"
                         + ("   within d_min + error bound" if col == DANGER else ""))
        ax.set_xlim(-1.4, 1.4); ax.set_ylim(0, 2.8); ax.set_zlim(-1.4, 1.4)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("right (m)", fontsize=8, color=MUTED)
        ax.set_ylabel("forward / depth (m)", fontsize=8, color=MUTED)
        ax.set_zlabel("up (m)", fontsize=8, color=MUTED)
        ax.tick_params(labelsize=7, colors=MUTED)
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_alpha(0.0)
        ax.view_init(elev=elev, azim=azim if azim is not None else az)
        ax.set_title(f"3D reconstruction ({len(now)} robot{'s' if len(now) != 1 else ''} seen)", fontsize=11, color=INK)
        seen = ", ".join(SHORT[r] for r in now) or "none"
        self.txt.set_text(f"robots seen by {self.camera}: {seen}\n" + ("\n".join(lines) if lines else
                          "robot-robot distance needs two robots in this camera's view"))

    def frames(self):
        """(k, annotated display frame) for every replay step, decoded sequentially."""
        targets = {f: k for k, f in enumerate(self.frames_idx)}
        for fidx, img in video_io.frames(self.video, color=True, start_frame=self.frames_idx[0]):
            if fidx > self.frames_idx[-1]:
                break
            if fidx in targets:
                yield targets[fidx], self.annotate(img, fidx)

    def interactive(self):
        from matplotlib.widgets import Button, Slider
        from tqdm import tqdm
        imgs = [None] * len(self.frames_idx)
        for k, img in tqdm(self.frames(), total=len(imgs), desc="loading video", unit="fr"):
            imgs[k] = img
        sax = self.fig.add_axes([0.62, 0.035, 0.30, 0.025])
        slider = Slider(sax, "time", 0, len(imgs) - 1, valinit=0, valstep=1)
        slider.valtext.set_visible(False)
        bax = self.fig.add_axes([0.53, 0.025, 0.06, 0.045])
        btn = Button(bax, "Play")
        state = {"k": 0, "playing": False}
        step_s = (self.frames_idx[1] - self.frames_idx[0]) / self.fps
        timer = self.fig.canvas.new_timer(interval=int(1000 * step_s))

        def tick():
            if state["playing"]:
                slider.set_val((state["k"] + 1) % len(imgs))

        def on_slide(v):
            state["k"] = int(v)
            self.draw(state["k"], imgs[state["k"]])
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
        from tqdm import tqdm
        step_s = (self.frames_idx[1] - self.frames_idx[0]) / self.fps
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        writer = video_io.H264Writer(path, 1 / step_s, (w, h))
        for k, img in tqdm(self.frames(), total=len(self.frames_idx), desc="render", unit="fr"):
            self.draw(k, img, azim=self.view[1] + orbit_deg_per_s * k * step_s)
            self.fig.canvas.draw()
            writer.write(np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3][:, :, ::-1])
        writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="2026-09-29")
    ap.add_argument("--camera", default="blue_rod")
    ap.add_argument("--start-s", type=float, default=387.0, help="start on the synced timeline (s)")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--fps", type=float, default=15.0, help="frames of footage shown per second (plays in real time)")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--save")
    ap.add_argument("--detections-dir", help="folder holding <session>_<camera>/ detections (default: output/)")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    em = json.loads((ROOT / "tracks" / "error_model.json").read_text())
    video, fps, by_frame, corners, tier, names = load(args.session, args.camera, em, args.detections_dir)
    step = max(1, int(round(fps / args.fps)))
    start_f, n = int(args.start_s * fps), int(args.seconds * fps)
    # detections made on every Nth frame only (e.g. --stride 12): replay exactly those frames
    det = np.array(sorted(by_frame))
    det_step = int(np.median(np.diff(det))) if len(det) > 1 else 1
    if det_step > 1:
        step = max(step, det_step) // det_step * det_step
        start_f -= start_f % det_step
    rr = RealReplay(video, fps, by_frame, corners, tier, names, em, args.camera, start_f, n, step, args.session)
    if args.save:
        rr.save(args.save)
        print(f"wrote {args.save}")
    else:
        rr.interactive()


if __name__ == "__main__":
    main()
