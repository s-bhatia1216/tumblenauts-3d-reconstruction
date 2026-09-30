"""Live progress bars for running detection jobs.

Usage:
    python progress.py output/2026-09-29_*                 # refreshes every 10 s
    python progress.py output/2026-09-29_* --once

For each output folder it reads progress.json (written by detect_tags.py while
it runs). For older runs without one, it falls back to the last frame in
detections.csv and needs --total (frames per video).
"""

import argparse
import csv
import json
import time
from pathlib import Path

BAR = 30


def read(folder, total):
    folder = Path(folder)
    prog = folder / "progress.json"
    if prog.exists():
        p = json.loads(prog.read_text())
        return p["frame"], p["total"], p.get("done", False)
    det = folder / "detections.csv"
    if not det.exists():
        return 0, total, False
    last = 0
    with open(det) as fh:
        for row in csv.reader(fh):
            if row and row[0].isdigit():
                last = int(row[0])
    return last, total, (folder / "summary.json").exists()


def fmt_eta(s):
    if s is None:
        return "  --:--"
    h, rem = divmod(int(s), 3600)
    return f"{h:3d}h{rem // 60:02d}m"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--total", type=int, help="frames per video, for runs without progress.json")
    ap.add_argument("--interval", type=float, default=10)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    history = {}  # folder -> list of (time, frame), for a measured rate
    while True:
        now = time.time()
        lines = []
        for f in args.folders:
            frame, total, done = read(f, args.total)
            total = total or 0
            hist = history.setdefault(f, [])
            hist.append((now, frame))
            hist[:] = [h for h in hist if now - h[0] < 600]  # rate over the last 10 min
            rate = None
            if len(hist) > 1 and hist[-1][1] > hist[0][1]:
                rate = (hist[-1][1] - hist[0][1]) / (hist[-1][0] - hist[0][0])
            frac = 1.0 if done else (frame / total if total else 0)
            eta = 0 if done else ((total - frame) / rate if rate else None)
            filled = int(frac * BAR)
            lines.append(f"{Path(f).name[:28]:28s} [{'#' * filled}{'.' * (BAR - filled)}] "
                         f"{frac:6.1%}  {frame:>6}/{total:<6} "
                         f"{(f'{rate:5.2f} fr/s' if rate else '  measuring') if not done else '       done'}  "
                         f"ETA {fmt_eta(eta)}")
        if not args.once:
            print("\033[2J\033[H", end="")  # clear screen
            print(time.strftime("%H:%M:%S"), "(Ctrl-C to exit; rate/ETA settle after a few refreshes)\n")
        print("\n".join(lines))
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
