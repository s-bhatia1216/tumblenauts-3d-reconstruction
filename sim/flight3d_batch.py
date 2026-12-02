"""Render both flight3d videos per parabola: the top rod camera and a floor camera.

Each parabola gets two views of the same replay (sim/flight3d.py):
    sim/out/flight3d/p<NN>_top_blue_rod.mp4      blue_rod, up on the rods (z ~ 1.4 m)
    sim/out/flight3d/p<NN>_floor_black_polka.mp4 black_polka, on the floor (z ~ 0)

Each render runs in its own subprocess (fresh matplotlib), logging to
sim/out/flight3d/logs/<video>.log; this script prints one line per finished
video. Watch progress with:
    tail -f sim/out/flight3d/render.log

Usage:
    python sim/flight3d_batch.py                 # all 16 parabolas, 3 workers
    python sim/flight3d_batch.py --parabolas 7 13 --workers 2
"""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sim/out/flight3d"
VIEWS = (("top", "blue_rod"), ("floor", "black_polka"))


def render(n, view, cam):
    out = OUT / f"p{n:02d}_{view}_{cam}.mp4"
    log = OUT / "logs" / f"p{n:02d}_{view}_{cam}.log"
    t0 = time.time()
    with open(log, "w") as fh:
        r = subprocess.run(
            [sys.executable, str(ROOT / "sim/flight3d.py"), "--parabola", str(n),
             "--camera", cam, "--save", str(out)],
            stdout=fh, stderr=subprocess.STDOUT)
    return n, view, cam, r.returncode, out, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabolas", type=int, nargs="*", default=list(range(16)))
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    jobs = [(n, view, cam) for n in args.parabolas for view, cam in VIEWS]
    print(f"{len(jobs)} videos, {args.workers} workers; per-video logs in {OUT}/logs/",
          flush=True)
    done = failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(render, *j): j for j in jobs}
        for fut in as_completed(futs):
            n, view, cam, rc, out, dt = fut.result()
            done += 1
            if rc == 0:
                mb = out.stat().st_size / 1e6
                print(f"[{done}/{len(jobs)}] p{n:02d} {view} ({cam}) ok  "
                      f"{dt / 60:.1f} min  {mb:.0f} MB", flush=True)
            else:
                failed += 1
                print(f"[{done}/{len(jobs)}] p{n:02d} {view} ({cam}) FAILED rc={rc}, "
                      f"see logs/p{n:02d}_{view}_{cam}.log", flush=True)
    print(f"done: {done - failed} ok, {failed} failed", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
