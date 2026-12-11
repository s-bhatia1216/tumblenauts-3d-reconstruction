"""3D replay of one simulated episode in matplotlib: no filter vs a safety filter.

Runs the same seed twice (no filter, and a safety filter) and draws both side by
side in the 2 x 2 x 2 m net box:
  solid dot         true robot
  hollow dot        camera estimate, inside its uncertainty sphere
  trail             last 4 s of motion
  arrow             thrust along the robot's heading (red = evasive burn forced by the filter)
  edge              safety graph: worst-case coast margin of a robot pair
                    (amber < 0.3 m, red < 0 = no certified-safe coast)
  red ring          failure-set entry (true distance < d_min)
In the no-filter run the margins come from a passive copy of Filter A that
observes but never acts, so both panels show the same quantity.

Usage:
    python sim/viz3d.py --show                                  # interactive window
    python sim/viz3d.py --save sim/out/replay3d.mp4             # video, orbiting camera
    python sim/viz3d.py --scenario dense --filter reach --seed 10016 --show
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "safety"))
import evaluate as ev  # noqa: E402
from tumblesim import Config, Simulator  # noqa: E402
from common import Bounds, robot_uncertainty  # noqa: E402
from coast_filter import CoastFilter  # noqa: E402

HZ = 15
TRAIL_S = 4.0
ROBOT_NAMES = ["Robot A", "Robot B", "Robot 7"]
ROBOT_COLORS = ["#3B4756", "#D23C8C", "#E46E22", "#2E8B57", "#2F6FA8", "#8E44AD"]
DANGER, WARN, INK, MUTED = "#C8323F", "#C98A00", "#16202B", "#5A6878"
MODE = ["run", "tumble", "coast", "evade (slew)"]


# ---------------------------------------------------------------- recording
def record(scenario, filt_name, seed, seconds):
    cfg = Config(blind_spots_json=ev.BLIND, error_model_json=ev.ERR, seed=seed, **ev.SCENARIOS[scenario])
    acting = ev.make_filter(filt_name, cfg) if filt_name != "none" else None
    observer = acting if isinstance(acting, CoastFilter) else CoastFilter(Bounds.from_error_model(ev.ERR),
                                                                           cfg.n_robots, cfg.arena_m, cfg.radius_m)
    every = int(round(1 / (HZ * cfg.dt)))
    n = cfg.n_robots
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    frames, k = [], {"n": 0}

    def policy(sim, s):
        out = acting(sim, s) if acting else {}
        if observer is not acting:
            observer(sim, s)  # passive: computes margins, output ignored
        if k["n"] % every == 0:
            forced = out.get("force_thrust", np.zeros(n, bool))
            allowed = out.get("thrust_allowed", np.ones(n, bool))
            requested = (s.mode == 0) & s.firing
            speed = [np.linalg.norm(observer.vel.velocity(i)[0]) for i in range(n)]
            h = ([observer.pair_h(observer.balls0[i], observer.balls0[j]) for i, j in pairs]
                 if hasattr(observer, "balls0") else [np.nan] * len(pairs))
            frames.append({
                "t": s.t, "p": s.p.copy(), "e": s.p_hat.copy(), "hd": s.heading.copy(), "m": s.mode.copy(),
                "r": np.array([robot_uncertainty(observer.b, s.tier[i], s.since_seen[i], speed[i]) for i in range(n)]),
                "th": (requested | forced) & allowed & (s.mode == 0), "fo": forced.copy(),
                "dn": requested & ~allowed, "ss": s.since_seen.copy(), "h": np.array(h)})
        k["n"] += 1
        return out

    sim = Simulator(cfg, policy=policy)
    sim.run(seconds, log_every=10 ** 9)
    entries = [(e[0], e[2]) for e in sim.events if e[1] == "near"]
    return cfg, {"frames": frames, "entries": entries, "pairs": pairs}


# ---------------------------------------------------------------- drawing
_U, _V = np.meshgrid(np.linspace(0, 2 * np.pi, 14), np.linspace(0, np.pi, 8))
SPHERE = np.stack([np.cos(_U) * np.sin(_V), np.sin(_U) * np.sin(_V), np.cos(_V)])


class Replay:
    def __init__(self, cfg, runs, labels, scenario):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.cfg, self.runs, self.labels, self.scenario = cfg, runs, labels, scenario
        self.n = cfg.n_robots
        self.names = [ROBOT_NAMES[i] if self.n <= 3 else f"Robot {i + 1}" for i in range(self.n)]
        self.N = min(len(r["frames"]) for r in runs)
        self.show = {"uncertainty": True, "trails": True, "safety graph": True}
        self.fig = plt.figure(figsize=(14, 8.2))
        # axes lifted and the status block raised so a six-robot margin readout (four pairs per
        # line, four lines) clears the legend at the bottom (2026-12-09)
        self.axes = [self.fig.add_axes([0.01 + 0.5 * c, 0.36, 0.48, 0.52], projection="3d") for c in range(2)]
        self.info = [self.fig.text(0.04 + 0.5 * c, 0.222, "", va="top", ha="left", family="monospace", fontsize=8,
                                   color=INK) for c in range(2)]
        self.fig.suptitle(f"Tumblenaut swarm replay: {scenario} scenario, same seed, both runs", fontsize=13,
                          color=INK, y=0.975)
        self.fig.text(0.5, 0.012, "solid: true robot   hollow: camera estimate + uncertainty sphere   "
                      "black arrow: thrust   red arrow: forced evasive burn   amber / red edge: pair margin "
                      "< 0.3 m / < 0   red ring: entry inside d_min", ha="center", fontsize=8, color=MUTED)
        self.view = (22, -55)

    def _box(self, ax):
        X, Y, Z = self.cfg.arena_m
        for a, b in [((0, 0, 0), (X, 0, 0)), ((X, 0, 0), (X, Y, 0)), ((X, Y, 0), (0, Y, 0)), ((0, Y, 0), (0, 0, 0)),
                     ((0, 0, Z), (X, 0, Z)), ((X, 0, Z), (X, Y, Z)), ((X, Y, Z), (0, Y, Z)), ((0, Y, Z), (0, 0, Z)),
                     ((0, 0, 0), (0, 0, Z)), ((X, 0, 0), (X, 0, Z)), ((X, Y, 0), (X, Y, Z)), ((0, Y, 0), (0, Y, Z))]:
            ax.plot(*zip(a, b), color="#8696A7", lw=1.1)

    def draw(self, k, azim=None):
        for c, (ax, run, label) in enumerate(zip(self.axes, self.runs, self.labels)):
            try:
                elev, az = ax.elev, ax.azim
            except AttributeError:
                elev, az = self.view
            ax.cla()
            fr = run["frames"][k]
            self._box(ax)
            if self.show["trails"]:
                k0 = max(0, k - int(TRAIL_S * HZ))
                tr = np.array([f["p"] for f in run["frames"][k0:k + 1]])
                for i in range(self.n):
                    ax.plot(tr[:, i, 0], tr[:, i, 1], tr[:, i, 2], color=ROBOT_COLORS[i], lw=1.4, alpha=0.45)
            if self.show["uncertainty"]:
                for i in range(self.n):
                    R = self.cfg.radius_m + fr["r"][i]
                    ax.plot_surface(*(fr["e"][i][:, None, None] + R * SPHERE), color=ROBOT_COLORS[i], alpha=0.10,
                                    linewidth=0, shade=False)
            if self.show["safety graph"]:
                for (i, j), h in zip(run["pairs"], fr["h"]):
                    if np.isfinite(h) and h < 0.3:
                        ax.plot(*zip(fr["p"][i], fr["p"][j]), color=DANGER if h < 0 else WARN, lw=3 if h < 0 else 2)
            for i in range(self.n):
                if fr["th"][i]:
                    ax.quiver(*fr["p"][i], *fr["hd"][i], length=0.25, color=DANGER if fr["fo"][i] else INK,
                              linewidth=2.2, arrow_length_ratio=0.35)
            ax.scatter(*fr["e"].T, s=40, facecolors="none", edgecolors=ROBOT_COLORS[:self.n], linewidths=1.5,
                       depthshade=False)
            ax.scatter(*fr["p"].T, s=110, c=ROBOT_COLORS[:self.n], edgecolors="white", linewidths=0.8, depthshade=False)
            for i in range(self.n):
                ax.text(*(fr["p"][i] + [0, 0, 0.09]), self.names[i], fontsize=8, ha="center", color=INK)
            recent = [(t, pr) for t, pr in run["entries"] if fr["t"] - 0.6 < t <= fr["t"]]
            for _, (i, j) in recent:
                ax.scatter(*((fr["p"][i] + fr["p"][j]) / 2), s=900, facecolors="none", edgecolors=DANGER,
                           linewidths=2.5, depthshade=False)
            X, Y, Z = self.cfg.arena_m
            ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
            ax.set_box_aspect((1, 1, 1))
            ax.set_xlabel("x (m)", fontsize=8, color=MUTED); ax.set_ylabel("y (m)", fontsize=8, color=MUTED)
            ax.set_zlabel("z (m)", fontsize=8, color=MUTED)
            ax.tick_params(labelsize=7, colors=MUTED)
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_alpha(0.0)
            ax.view_init(elev=elev, azim=azim if azim is not None else az)
            n_ent = sum(t <= fr["t"] for t, _ in run["entries"])
            ax.set_title(f"{label}\nt = {fr['t']:5.1f} s    failure-set entries: {n_ent}", fontsize=11,
                         color=DANGER if n_ent else INK, pad=14)
            self.info[c].set_text(self._status(fr, run["pairs"]))

    def _status(self, fr, pairs):
        rows = []
        for i in range(self.n):
            if fr["fo"][i]:
                st = "FORCED BURN"
            elif fr["th"][i]:
                st = "thrusting"
            elif fr["dn"][i]:
                st = "thrust denied"
            else:
                st = MODE[fr["m"][i]] + (" (coasting)" if fr["m"][i] == 0 else "")
            seen = f"unseen {fr['ss'][i]:.1f} s" if fr["ss"][i] > 0.05 else "seen"
            rows.append(f"{self.names[i]:<8} {st:<15} {seen:<13} ±{fr['r'][i]:.2f} m")
        # wrap the pair margins five per line so the readout stays inside its half of the figure
        # (15 pairs for six robots ran into the other panel's text, 2026-12-09)
        items = [f"{self.names[i][-1]}-{self.names[j][-1]} {h:+.2f}" for (i, j), h in zip(pairs, fr["h"])
                 if np.isfinite(h)]
        chunks = ["   ".join(items[k:k + 4]) for k in range(0, len(items), 4)] or [""]
        margins = ("\n" + " " * 29).join(chunks)
        return "\n".join(rows) + f"\nworst-case coast margin (m): {margins}"

    # ------------------------------------------------------------ interactive
    def interactive(self):
        from matplotlib.widgets import Button, CheckButtons, Slider
        plt = self.plt
        dt_ms = int(1000 / HZ)
        sax = self.fig.add_axes([0.20, 0.065, 0.55, 0.025])
        slider = Slider(sax, "time (s)", 0, self.N - 1, valinit=0, valstep=1)
        slider.valtext.set_visible(False)
        bax = self.fig.add_axes([0.08, 0.055, 0.08, 0.045])
        btn = Button(bax, "Play")
        cax = self.fig.add_axes([0.80, 0.035, 0.15, 0.09])
        checks = CheckButtons(cax, list(self.show), list(self.show.values()))
        for spine in cax.spines.values():
            spine.set_visible(False)
        state = {"k": 0, "playing": False}
        timer = self.fig.canvas.new_timer(interval=dt_ms)

        def step():
            if state["playing"]:
                state["k"] = (state["k"] + 1) % self.N
                slider.set_val(state["k"])

        timer.add_callback(step)

        def on_slide(v):
            state["k"] = int(v)
            self.draw(state["k"])
            self.fig.canvas.draw_idle()

        def on_play(_):
            state["playing"] = not state["playing"]
            btn.label.set_text("Pause" if state["playing"] else "Play")
            (timer.start if state["playing"] else timer.stop)()

        def on_check(label):
            self.show[label] = not self.show[label]
            self.draw(state["k"])
            self.fig.canvas.draw_idle()

        slider.on_changed(on_slide)
        btn.on_clicked(on_play)
        checks.on_clicked(on_check)
        first = self.runs[0]["entries"]
        start = int(max(0, (first[0][0] - 2) if first else 0) * HZ)
        slider.set_val(min(start, self.N - 1))
        self._keep = (slider, btn, checks, timer)  # keep widgets alive
        plt.show()

    # ------------------------------------------------------------ video
    def save(self, path, fps=HZ, orbit_deg_per_s=6.0, width_px=None):
        import video_io
        from tqdm import tqdm
        if width_px:
            w_in = (2 * (width_px // 2)) / 100
            self.fig.set_size_inches(w_in, 2 * int(w_in * 7.6 / 14 / 2 * 100) / 100 / 1.0)
        else:
            self.fig.set_size_inches(14, 7.6)
        dup = max(int(round(fps / HZ)), 1)  # duplicate frames to reach the container fps
        for c, ax in enumerate(self.axes):
            ax.set_position([0.01 + 0.5 * c, 0.25, 0.48, 0.61])
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        writer = video_io.H264Writer(path, fps, (w, h))
        for k in tqdm(range(self.N), desc="render", unit="fr"):
            self.draw(k, azim=self.view[1] + orbit_deg_per_s * k / HZ)
            self.fig.canvas.draw()
            img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
            for _ in range(dup):
                writer.write(img[:, :, ::-1])
        writer.release()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="adversarial")
    ap.add_argument("--filter", default="coast")
    ap.add_argument("--seed", type=int, default=10013)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--show", action="store_true", help="open the interactive window")
    ap.add_argument("--save", help="write an MP4 (H.264) instead")
    ap.add_argument("--title", help="replace the default title bar")
    ap.add_argument("--save-fps", type=int, help="container fps (frames duplicated from the 15 Hz recording)")
    ap.add_argument("--width-px", type=int, help="output width in pixels (default 1400)")
    args = ap.parse_args()
    if args.save:
        matplotlib.use("Agg")
    cfg, none_run = record(args.scenario, "none", args.seed, args.seconds)
    _, filt_run = record(args.scenario, args.filter, args.seed, args.seconds)
    name = {"none": "No filter", "coast": "Filter A: coast barrier", "reach": "Filter B: reachability",
            "coast_strict": "Filter A (strict)", "reach_strict": "Filter B (strict)",
            "fleet": "Filter F: fleet predictive monitor", "fleet_strict": "Filter F (strict)",
            "priority": "Filter P: priority recovery", "evade": "Filter E: evasive tumble"}.get(args.filter,
                                                                                                args.filter)
    print(f"no filter: {len(none_run['entries'])} entries, {name}: {len(filt_run['entries'])} entries")
    rp = Replay(cfg, [none_run, filt_run], ["No filter", name], args.scenario)
    if args.title:
        rp.fig.suptitle(args.title, fontsize=13, y=0.975)
    if args.save:
        rp.save(args.save, fps=args.save_fps or HZ, width_px=args.width_px)
        print(f"wrote {args.save}")
    else:
        rp.interactive()


if __name__ == "__main__":
    main()
