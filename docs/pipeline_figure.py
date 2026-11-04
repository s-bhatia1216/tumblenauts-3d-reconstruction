"""One-page figure of the 3D reconstruction pipeline: steps, tools and the key ideas.

Uses the repository's own outputs where they exist (sync offsets, a detected
tag, the focal-length sweep, the error model and per-camera tracks).

Usage:
    python docs/pipeline_figure.py            # writes docs/pipeline_overview.png
"""

import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "pipeline_overview.png"

INK, MUTED, GRID = "#1f2430", "#6b7280", "#e5e7eb"
C = {"cap": "#4c78a8", "sync": "#72b7b2", "det": "#f58518", "pose": "#e45756",
     "dist": "#54a24b", "err": "#b279a2", "use": "#9d755d"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#9ca3af",
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left"})


def panel_title(ax, letter, text, color):
    ax.set_title(f"{letter}  {text}", color=color, pad=8)


def pipeline_row(ax):
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 1)
    ax.axis("off")
    steps = [
        ("cap", "1  Record", "5 DJI Osmo Action 6\n4K, 60 / 120 fps\n3 floor + 2 rod cameras", "hardware"),
        ("sync", "2  Sync", "audio cross-correlation\noffset + clock drift\nper camera", "sync_cameras.py\nnumpy, ffmpeg"),
        ("det", "3  Detect tags", "AprilTag tag16h5 (side)\ntag25h9 (underside)\ncorners per frame", "detect_tags.py\npupil-apriltags"),
        ("pose", "4  Tag pose", "PnP: 4 corners + tag size\n+ focal length\n-> tag in 3D (metres)", "relative_tracks.py\nOpenCV solvePnP"),
        ("dist", "5  Robot distances", "robot centre behind tag\ndistance per robot pair\nin each camera's frame", "relative_tracks.py\nnumpy"),
        ("err", "6  Error model", "cameras that see the same\npair must agree:\nerror = spread / sqrt 2", "error_model.py\nnumpy, scipy"),
        ("use", "7  Use it", "failure set d_min = 0.11 m\nsimulator sensor noise\nsafety filters", "sim/, safety/"),
    ]
    for k, (key, head, body, tool) in enumerate(steps):
        x = k + 0.06
        col = C[key]
        ax.add_patch(FancyBboxPatch((x, 0.08), 0.84, 0.84, boxstyle="round,pad=0.0,rounding_size=0.06",
                                    fc=col + "1a", ec=col, lw=2))
        ax.text(x + 0.42, 0.83, head, ha="center", va="center", weight="bold", color=col, fontsize=12)
        ax.text(x + 0.42, 0.56, body, ha="center", va="center", color=INK, fontsize=9, linespacing=1.35)
        ax.text(x + 0.42, 0.21, tool, ha="center", va="center", color=MUTED, fontsize=8.5,
                family="DejaVu Sans Mono", linespacing=1.3)
        if k < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + 0.86, 0.5), (x + 1.04, 0.5), arrowstyle="-|>",
                                         mutation_scale=16, color=MUTED, lw=1.5))


def sync_panel(ax):
    d = json.load(open(ROOT / "output/2026-10-15_sync/sync.json"))
    cams = d["cameras"]
    names = sorted(cams, key=lambda c: cams[c]["offset_s"])
    off = [cams[c]["offset_s"] for c in names]
    res = [cams[c]["residual_rms_ms"] for c in names]
    y = np.arange(len(names))
    ax.barh(y, off, color=C["sync"], height=0.55)
    for yi, o, r in zip(y, off, res):
        ax.text(min(o, 0) - 4, yi, f"{o:7.1f} s   fit residual {r:.2f} ms", va="center", ha="right", fontsize=8.5)
    ax.set_yticks(y, names)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-420, 20)
    ax.set_xlabel("start offset vs blue_rod (s)")
    ax.grid(axis="x", color=GRID)
    panel_title(ax, "A", "Cameras started minutes apart; audio lines them up", C["sync"])
    ax.text(0.0, -0.2, "2026-10-15 session. Clock drift is also fitted (up to 3.5 ppm),\n"
            "so frame N is the same instant in every camera (about 1 to 2 ms).",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")


def tag_panel(ax):
    folder = ROOT / "output/2026-09-23_clip03_4k60_bench_robot7"
    rows = list(csv.DictReader(open(folder / "detections.csv")))
    best = max(rows, key=lambda r: float(r["side_px"]))
    cap = cv2.VideoCapture(str(folder / "annotated.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 59.94
    cap.set(cv2.CAP_PROP_POS_MSEC, float(best["time_s"]) * 1000)
    ok, frame = cap.read()
    corners = np.array(json.loads(best["corners"]))
    if ok:
        h, w = frame.shape[:2]
        sx, sy = w / 3840, h / 2160
        cx, cy, half = float(best["cx"]) * sx, float(best["cy"]) * sy, 2.4 * float(best["side_px"]) * sx
        x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
        y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
        ax.imshow(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        pts = np.c_[corners[:, 0] * sx - x0, corners[:, 1] * sy - y0]
        ax.add_patch(Polygon(pts, fill=False, ec=C["det"], lw=2.5))
        for i, (px, py) in enumerate(pts):
            ax.plot(px, py, "o", color=C["det"], ms=7, mec="white")
            ax.text(px, py, f"  {i + 1}", color="white", weight="bold", fontsize=10,
                    bbox=dict(fc=C["det"], ec="none", pad=1.5))
    ax.set_xticks([])
    ax.set_yticks([])
    panel_title(ax, "B", "A detected tag: ID + 4 corner pixels", C["det"])
    ax.set_xlabel(f"{best['family']} id {best['tag_id']} ({best['name']}), side {float(best['side_px']):.0f} px",
                  fontsize=8.5, color=MUTED)


def pinhole_panel(ax):
    ax.set_xlim(-0.3, 10.5)
    ax.set_ylim(-3.2, 3.6)
    ax.axis("off")
    panel_title(ax, "C", "Focal length turns tag size in pixels into distance", C["pose"])
    # camera centre, image plane, tag
    ax.plot(0, 0, "o", color=INK, ms=8)
    ax.text(0, -0.55, "camera\ncentre", ha="center", va="top", fontsize=8.5)
    ax.plot([2, 2], [-1.6, 1.6], color=C["cap"], lw=3)
    ax.text(2, 1.85, "image\n(sensor)", ha="center", fontsize=8.5, color=C["cap"])
    ax.plot([9, 9], [-2.4, 2.4], color=C["det"], lw=5)
    ax.text(9, 2.7, "tag", ha="center", fontsize=9, color=C["det"], weight="bold")
    for yy in (2.4, -2.4):
        ax.plot([0, 9], [0, yy], color=MUTED, lw=1, ls="--")
    ax.annotate("", (2.25, 2.4 * 2 / 9), (2.25, -2.4 * 2 / 9), arrowprops=dict(arrowstyle="<->", color=C["cap"]))
    ax.text(2.4, 0, "s  (pixels)", va="center", fontsize=9, color=C["cap"])
    ax.annotate("", (9.35, 2.4), (9.35, -2.4), arrowprops=dict(arrowstyle="<->", color=C["det"]))
    ax.text(9.5, 0, "S\n38.4 mm\n(calipers)", va="center", fontsize=8.5, color=C["det"])
    ax.annotate("", (0, -2.0), (2, -2.0), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(1, -2.35, "f  (pixels)", ha="center", fontsize=9)
    ax.annotate("", (0, -2.85), (9, -2.85), arrowprops=dict(arrowstyle="<->", color=INK))
    ax.text(4.5, -3.2, "Z  (metres)", ha="center", fontsize=9)
    ax.text(4.6, 2.9, r"similar triangles:   $Z = f \cdot S \,/\, s$", ha="center", fontsize=12,
            bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.4"))
    ax.text(4.6, 1.95, "f = 1270 px, s = 30 px  ->  Z = 1.63 m\nwrong f by 10%  ->  every distance off by 10%",
            ha="center", fontsize=8.5, color=MUTED)


def pnp_panel(ax):
    panel_title(ax, "D", "PnP: tag pose in 3D, robot centre behind it", C["pose"])
    # camera frustum at origin looking along +z
    fr = np.array([[-0.35, -0.2, 0.5], [0.35, -0.2, 0.5], [0.35, 0.2, 0.5], [-0.35, 0.2, 0.5]])
    for p in fr:
        ax.plot([0, p[0]], [0, p[2]], [0, p[1]], color=C["cap"], lw=1)
    ax.plot(*np.c_[fr[:, 0], fr[:, 2], fr[:, 1]][list(range(4)) + [0]].T, color=C["cap"], lw=1.5)
    ax.text(0, -0.05, -0.35, "camera", color=C["cap"], fontsize=8.5)
    # tag square, rotated
    t = np.array([0.5, 0.15, 2.2])
    ang = np.radians(35)
    R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    sq = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 0.18
    P = sq @ R.T + t
    ax.add_collection3d(Poly3DCollection([P[:, [0, 2, 1]]], fc=C["det"], ec=INK, alpha=0.9))
    for p in P:
        ax.plot([0, p[0]], [0, p[2]], [0, p[1]], color=C["det"], lw=0.6, ls=":")
    # tag axes
    n = R @ np.array([0, 0, 1])
    for v, col in ((R[:, 0], "#d62728"), (R[:, 1], "#2ca02c"), (n, "#1f77b4")):
        e = t + 0.35 * v
        ax.plot([t[0], e[0]], [t[2], e[2]], [t[1], e[1]], color=col, lw=2)
    # robot centre along the viewing ray, one enclosure radius behind
    ray = t / np.linalg.norm(t)
    c = t + 0.45 * ray
    ax.plot([0, c[0]], [0, c[2]], [0, c[1]], color=MUTED, lw=1, ls="--")
    ax.scatter([c[0]], [c[2]], [c[1]], s=60, color=C["dist"], depthshade=False)
    ax.text(c[0] + 0.08, c[2], c[1] + 0.05, "robot centre\n(+45 mm side tag,\n+55 mm underside)",
            fontsize=7.5, color=C["dist"])
    ax.text(t[0] - 0.9, t[2], t[1] + 0.45, "4 corners + 38.4 mm size\n-> rotation R, position t",
            fontsize=7.5, color=C["det"])
    ax.set_xlim(-0.6, 1.4)
    ax.set_ylim(0, 3)
    ax.set_zlim(-0.6, 0.8)
    ax.set_box_aspect((2, 3, 1.4), zoom=1.6)
    ax.set_axis_off()
    ax.view_init(elev=18, azim=-62)
    ax.text2D(0.02, 0.0, "cv2.solvePnP(..., SOLVEPNP_IPPE), one pose per visible tag;\n"
              "tags on the same robot are averaged.", transform=ax.transAxes, fontsize=8, color=MUTED)


def sweep_panel(ax):
    eb = json.load(open(ROOT / "tracks/2026-09-29/error_bound.json"))
    sw = eb["focal_sweep"]
    f = np.array(sorted(float(k) for k in sw))
    med = np.array([sw[k]["median_abs_m"] for k in sorted(sw, key=float)]) * 100
    ax.plot(f, med, "-o", color=C["pose"], ms=4)
    ax.axvline(1270, color=C["dist"], lw=2)
    ax.text(1280, med.max() * 0.92, "chosen\nf = 1270 px", color=C["dist"], fontsize=9, weight="bold")
    f_prov = eb.get("focal_px_provisional", 1552)
    ax.axvline(f_prov, color=MUTED, lw=1.2, ls="--")
    ax.text(f_prov + 10, med.max() * 0.6, f"board\ncalibration\n{f_prov:.0f} px\n(provisional)",
            color=MUTED, fontsize=8)
    ax.set_xlabel("focal length tried (px)")
    ax.set_ylabel("cameras disagree by (cm, median)")
    ax.grid(color=GRID)
    panel_title(ax, "E", "Finding f with no calibration board", C["pose"])
    ax.text(0.0, -0.2, "Swept f; for each value, compared robot-pair distances between\n"
            f"cameras at the same instant ({sw[next(iter(sw))]['n']:,} comparisons).",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")


def agree_panel(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    panel_title(ax, "F", "Why distances, not positions", C["dist"])
    ra, rb = np.array([4.0, 4.3]), np.array([7.0, 3.2])
    for cam, lab in (((1.0, 0.8), "camera 1"), ((9.2, 0.8), "camera 2")):
        ax.add_patch(Polygon([cam, (cam[0] - 0.35, cam[1] - 0.5), (cam[0] + 0.35, cam[1] - 0.5)],
                             color=C["cap"]))
        ax.text(cam[0], cam[1] - 0.85, lab, ha="center", fontsize=8.5, color=C["cap"])
        for r in (ra, rb):
            ax.plot([cam[0], r[0]], [cam[1], r[1]], color=GRID, lw=1)
    for r, lab in ((ra, "robot A"), (rb, "robot B")):
        ax.add_patch(plt.Circle(r, 0.38, color=C["dist"]))
        ax.text(r[0], r[1] + 0.55, lab, ha="center", fontsize=8.5)
    ax.annotate("", rb, ra, arrowprops=dict(arrowstyle="<->", color=INK, lw=1.5))
    ax.text(5.6, 4.1, "d", fontsize=12, weight="bold")
    ax.text(5, 6.1, "The camera positions were never measured precisely,\n"
            "but the distance d between two robots is the same in every\n"
            "camera's frame. So each camera measures d on its own.",
            ha="center", va="top", fontsize=8.5, linespacing=1.4)
    ax.text(5, 1.9, r"$\sigma_d \approx \mathrm{std}(d_1 - d_2)\,/\,\sqrt{2}$", ha="center", fontsize=12,
            bbox=dict(fc="white", ec=GRID, boxstyle="round,pad=0.4"))
    ax.text(5, 1.15, "two independent errors add, so the gap is sqrt 2 times one error;\n"
            "this gives an error bound with no ground truth", ha="center", fontsize=8, color=MUTED, va="top")


def error_panel(ax):
    em = json.load(open(ROOT / "tracks/error_model.json"))
    bins = np.linspace(0, 60, 61)
    for tier, col, lab in (("trusted", C["dist"], "trusted: blue_floor, blue_rod, pink_rod"),
                           ("low_trust", C["err"], "low-trust: black_floor, pink_floor")):
        e = np.abs(np.array(em["error_samples_m"][tier])) * 100
        st = em["pair_distance_error_m"][tier]
        ax.hist(e, bins=bins, density=True, alpha=0.55, color=col,
                label=f"{lab}\nmedian {st['median'] * 100:.1f} cm, p95 {st['p95'] * 100:.0f} cm")
        ax.axvline(st["p95"] * 100, color=col, ls="--", lw=1.3)
    ax.set_yscale("log")
    ax.set_xlabel("robot-pair distance error (cm)")
    ax.set_ylabel("density (log)")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(color=GRID)
    panel_title(ax, "G", "Measured tracking error, per camera tier", C["err"])
    ax.text(0.0, -0.2, "Dashed: 95th-percentile bounds. Trusted bound sets the\n"
            "failure distance d_min = 0.11 m and the simulator's sensor noise.",
            transform=ax.transAxes, fontsize=8, color=MUTED, va="top")


def tracks_panel(ax):
    rows = [r for r in csv.DictReader(open(ROOT / "tracks/2026-09-29/per_camera_tracks.csv"))
            if r["camera"] == "blue_rod"]
    cols = {"Robot A": "#333333", "Robot B": "#e377c2", "Robot 7": "#ff7f0e"}
    for name, col in cols.items():
        pts = np.array([[float(r["x_m"]), float(r["y_m"]), float(r["z_m"])] for r in rows
                        if r["robot"].startswith(name)])
        if len(pts):
            ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], ".", ms=1.5, color=col, alpha=0.6, label=name)
    ax.scatter([0], [0], [0], marker="^", s=60, color=C["cap"])
    ax.text(0, 0, 0, "  blue_rod", color=C["cap"], fontsize=8)
    ax.set_xlabel("x (m)", fontsize=8, labelpad=-4)
    ax.set_ylabel("depth z (m)", fontsize=8, labelpad=-4)
    ax.set_zlabel("y (m)", fontsize=8, labelpad=-4)
    ax.tick_params(labelsize=7, pad=-2)
    ax.invert_zaxis()
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect(None, zoom=1.15)
    ax.legend(fontsize=8, frameon=False, loc="upper left", markerscale=6)
    panel_title(ax, "H", "Result: 3D tracks in one camera's frame", C["dist"])


def tools_panel(ax):
    ax.axis("off")
    panel_title(ax, "I", "Tools", INK)
    items = [
        ("Python 3.11", "conda env, native arm64 (Apple Silicon)"),
        ("OpenCV", "solvePnP, lens model, video I/O"),
        ("pupil-apriltags", "tag detection (C library, fast)"),
        ("SAM 2 (ultralytics)", "robot outlines, step 2 of README"),
        ("numpy / scipy", "sync fits, sweeps, error stats"),
        ("ffmpeg + VideoToolbox", "hardware 4K decode, H.264 out"),
        ("matplotlib", "every plot, 2D/3D replays, this figure"),
        ("tqdm", "progress bars on long jobs"),
        ("Git + Git LFS", "code on GitHub, videos and weights in LFS"),
        ("Calipers + tape", "tag sizes, enclosure, camera positions"),
    ]
    for k, (a, b) in enumerate(items):
        y = 0.97 - k * 0.1
        ax.text(0.0, y, a, weight="bold", fontsize=9.5, color=INK, transform=ax.transAxes, va="top")
        ax.text(0.0, y - 0.042, b, fontsize=8.5, color=MUTED, transform=ax.transAxes, va="top")


def main():
    fig = plt.figure(figsize=(22, 17), facecolor="white")
    fig.suptitle("Tumblenauts: how the 3D reconstruction works", x=0.03, ha="left", y=0.985,
                 fontsize=22, weight="bold", color=INK)
    fig.text(0.03, 0.955, "From five unsynchronised action cameras to robot-to-robot distances with a measured "
             "error bound. Panels A, B, E, G, H use real data from the repository.",
             fontsize=11.5, color=MUTED)
    gs = fig.add_gridspec(4, 4, height_ratios=[0.55, 1, 1, 1], left=0.06, right=0.985, top=0.93,
                          bottom=0.06, hspace=0.5, wspace=0.28)
    pipeline_row(fig.add_subplot(gs[0, :]))
    sync_panel(fig.add_subplot(gs[1, 0]))
    tag_panel(fig.add_subplot(gs[1, 1]))
    pinhole_panel(fig.add_subplot(gs[1, 2:]))
    pnp_panel(fig.add_subplot(gs[2, 0:2], projection="3d"))
    sweep_panel(fig.add_subplot(gs[2, 2]))
    agree_panel(fig.add_subplot(gs[2, 3]))
    error_panel(fig.add_subplot(gs[3, 0]))
    tracks_panel(fig.add_subplot(gs[3, 1:3], projection="3d"))
    tools_panel(fig.add_subplot(gs[3, 3]))
    fig.savefig(OUT, dpi=110)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
