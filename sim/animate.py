"""Side-by-side animation of one simulated episode: no filter vs a safety filter.

Both panels use the same seed. Top view of the arena:
  solid circle     true robot (enclosure diameter)
  dashed ring      camera estimate, with its uncertainty radius
  arrow            thrust along the robot's heading (red = forced evasive burn)
  red flash        failure-set entry (true distance < d_min)

Usage:
    python sim/animate.py --scenario adversarial --filter coast --seed 10012 --seconds 60
    python sim/animate.py --find --scenario adversarial --filter coast   # pick a seed that shows a difference
Writes sim/out/anim_<scenario>_<filter>_<seed>.mp4 (H.264).
"""

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrow  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reconstruction"))
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "safety"))
import video_io  # noqa: E402
import evaluate as ev  # noqa: E402
from tumblesim import Config, Simulator  # noqa: E402
from common import robot_uncertainty  # noqa: E402

COLORS = ["#2a6fb0", "#d0762a", "#3a9a5b", "#9b59b6", "#c0392b", "#16a085"]
FPS = 30


def run(scenario, filt_name, seed, seconds):
    cfg = Config(blind_spots_json=ev.BLIND, error_model_json=ev.ERR, seed=seed, **ev.SCENARIOS[scenario])
    filt = ev.make_filter(filt_name, cfg)
    frames = []
    every = int(round(1 / (FPS * cfg.dt)))
    count = {"k": 0}

    nosafe_prev = {"v": 0}

    def policy(sim, s):
        out = filt(sim, s) if filt else {}
        if count["k"] % every == 0:
            forced = out.get("force_thrust", np.zeros(cfg.n_robots, bool))
            allowed = out.get("thrust_allowed", np.ones(cfg.n_robots, bool))
            requested = (s.mode == 0) & s.firing
            if filt is not None:
                speed = np.array([np.linalg.norm(filt.vel.velocity(i)[0]) for i in range(cfg.n_robots)])
                rho = np.array([robot_uncertainty(filt.b, s.tier[i], s.since_seen[i], speed[i])
                                for i in range(cfg.n_robots)])
            else:
                rho = np.full(cfg.n_robots, np.nan)
            ns = filt.stats.get("fallback_uncertified", 0) if filt is not None else 0
            frames.append({"t": s.t, "p": s.p.copy(), "p_hat": s.p_hat.copy(), "heading": s.heading.copy(),
                           "thrust": ((requested | forced) & allowed & (s.mode == 0)), "forced": forced.copy(),
                           "denied": requested & ~allowed, "seen": s.since_seen == 0, "rho": rho,
                           "since": s.since_seen.copy(), "mode": s.mode.copy(),
                           "nosafe": ns > nosafe_prev["v"]})
            nosafe_prev["v"] = ns
        count["k"] += 1
        return out

    sim = Simulator(cfg, policy=policy)
    sim.run(seconds, log_every=10 ** 9)
    entries = [e[0] for e in sim.events if e[1] == "near"]
    return cfg, frames, entries


def find_seed(scenario, filt, seconds, tries=40):
    best = None
    for seed in range(10_000, 10_000 + tries):
        _, _, e0 = run(scenario, "none", seed, seconds)
        _, _, e1 = run(scenario, filt, seed, seconds)
        score = len(e0) - len(e1)
        print(f"seed {seed}: no filter {len(e0)} entries, {filt} {len(e1)}")
        if best is None or score > best[0]:
            best = (score, seed)
    print(f"best seed {best[1]}")
    return best[1]


def draw_panel(ax, cfg, fr, entries_so_far, flash, title, show_unc, mark_no_safe=False):
    ax.clear()
    L = cfg.arena_m
    ax.add_patch(plt.Rectangle((0, 0), L[0], L[1], fill=False, lw=2, ec="#555"))
    evb = fr.get("evburn", np.zeros(cfg.n_robots, bool))
    for i in range(cfg.n_robots):
        col = COLORS[i % len(COLORS)]
        x, y = fr["p"][i, :2]
        ax.add_patch(Circle((x, y), cfg.radius_m, color=col, zorder=3))
        if show_unc and not np.isnan(fr["rho"][i]):
            xe, ye = fr["p_hat"][i, :2]
            ax.add_patch(Circle((xe, ye), cfg.radius_m + fr["rho"][i], fill=False, ls="--", lw=1, ec=col, zorder=2))
        if fr["thrust"][i]:
            h = fr["heading"][i, :2]
            if np.linalg.norm(h) > 1e-6:
                h = h / np.linalg.norm(h) * 0.18
                ax.add_patch(FancyArrow(x, y, h[0], h[1], width=0.012, head_width=0.05, length_includes_head=True,
                                        color="#c0392b" if (fr["forced"][i] or evb[i]) else "#222", zorder=4))
        if fr.get("mode") is not None and fr["mode"][i] == 3:  # commanded evasive tumble: flywheel slew
            ax.text(x, y - 0.12, "EVADE (slew)", ha="center", fontsize=8, color="#c0392b", weight="bold")
        elif evb[i]:
            ax.text(x, y - 0.12, "evasive burn", ha="center", fontsize=8, color="#c0392b", weight="bold")
        if fr["since"][i] > 0.3:
            ax.text(x, y + 0.08, f"unseen {fr['since'][i]:.1f}s", ha="center", fontsize=7, color="#888")
    if mark_no_safe and fr.get("nosafe"):
        ax.add_patch(plt.Rectangle((0, 0), L[0], L[1], fill=False, lw=5, ec="#c0392b", zorder=6))
        ax.text(L[0] / 2, L[1] - 0.10, "no certified action exists", ha="center", fontsize=10,
                color="#c0392b", weight="bold", zorder=7)
    if flash:
        ax.add_patch(plt.Rectangle((0, 0), L[0], L[1], color="#e74c3c", alpha=0.18, zorder=1))
    ax.set_xlim(-0.05, L[0] + 0.05)
    ax.set_ylim(-0.05, L[1] + 0.05)
    ax.set_aspect("equal")
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2])
    ax.set_title(f"{title}\nt = {fr['t']:5.1f} s   failure-set entries: {entries_so_far}", fontsize=11)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="adversarial")
    ap.add_argument("--filter", default="coast")
    ap.add_argument("--left-filter", default="none", help="filter for the left panel (default: no filter)")
    ap.add_argument("--seed", type=int, default=10_000)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--start-s", type=float, help="render only from this episode time")
    ap.add_argument("--end-s", type=float, help="render only up to this episode time")
    ap.add_argument("--title", help="title bar text (scenario, seed, filter)")
    ap.add_argument("--mark-no-safe", action="store_true",
                    help="red border + label on steps where even all-coast fails the check")
    ap.add_argument("--width-px", type=int, help="output width in pixels (default 1200)")
    ap.add_argument("--out", help="output path (default sim/out/anim_<scenario>_<filter>_<seed>.mp4)")
    ap.add_argument("--find", action="store_true")
    args = ap.parse_args()
    seed = find_seed(args.scenario, args.filter, args.seconds) if args.find else args.seed

    cfg, fr0, e0 = run(args.scenario, args.left_filter, seed, args.seconds)
    _, fr1, e1 = run(args.scenario, args.filter, seed, args.seconds)
    names = {"none": "No filter", "coast": "Filter A: coast barrier", "reach": "Filter B: reachability",
             "coast_strict": "Filter A (strict)", "reach_strict": "Filter B (strict)",
             "fleet": "Filter F: fleet predictive monitor", "fleet_strict": "Filter F (strict)",
             "priority": "Filter P: priority recovery", "evade": "Filter E: evasive tumble"}
    for frames in (fr0, fr1):  # evasive burn = the 0.5 s window right after a slew ends
        left = np.zeros(cfg.n_robots)
        for k in range(len(frames)):
            if k > 0:
                ended = (frames[k - 1]["mode"] == 3) & (frames[k]["mode"] == 0)
                left[ended] = 0.5
            frames[k]["evburn"] = (left > 0) & frames[k]["thrust"]
            left = np.maximum(left - 1.0 / FPS, 0)
    out = Path(args.out) if args.out else ROOT / "sim" / "out" / f"anim_{args.scenario}_{args.filter}_{seed}.mp4"
    if args.width_px:
        wpx = 2 * (args.width_px // 2)
        fig, ax = plt.subplots(1, 2, figsize=(wpx / 100, 2 * int(wpx * 6.4 / 12 / 2) / 100), dpi=100)
    else:
        fig, ax = plt.subplots(1, 2, figsize=(12, 6.4), dpi=100)
    fig.text(0.5, 0.02, "solid: true robot   dashed: camera estimate + uncertainty   "
             "black arrow: thrust   red arrow: forced or evasive burn   red flash: entry (< d_min)",
             ha="center", fontsize=9, color="#444")
    if args.title:
        fig.suptitle(args.title, fontsize=12, y=0.985)
    w, h = fig.canvas.get_width_height()
    writer = video_io.H264Writer(out, FPS, (w, h))
    n = min(len(fr0), len(fr1))
    t0 = args.start_s if args.start_s is not None else -np.inf
    t1 = args.end_s if args.end_s is not None else np.inf
    left_title = f"No filter ({args.scenario})" if args.left_filter == "none" else names.get(args.left_filter,
                                                                                             args.left_filter)
    for k in tqdm(range(n), desc="render", unit="fr"):
        t = fr0[k]["t"]
        if not (t0 <= t <= t1):
            continue
        draw_panel(ax[0], cfg, fr0[k], sum(x <= t for x in e0), any(t - 0.4 <= x <= t for x in e0),
                   left_title, args.left_filter != "none", args.mark_no_safe and args.left_filter != "none")
        draw_panel(ax[1], cfg, fr1[k], sum(x <= t for x in e1), any(t - 0.4 <= x <= t for x in e1),
                   names.get(args.filter, args.filter), True, args.mark_no_safe)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        writer.write(img[:, :, ::-1])
    writer.release()
    print(f"wrote {out}  ({args.left_filter}: {len(e0)} entries, {args.filter}: {len(e1)} entries)")


if __name__ == "__main__":
    main()
