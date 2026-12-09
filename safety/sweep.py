"""Run the Monte Carlo suite (evaluate.py) as parallel (scenario, filter) jobs.

Each job is one evaluate.py process writing to <out>/jobs/<scenario>_<filter>/;
when every job is done the per-job results are merged into <out>/results.json
in evaluate.py's layout, so plot_results.py and the comparison scripts read it
unchanged. Seeds are the same as a sequential run (10000 + episode), so the
results are paired across filters exactly as before.

Progress: <out>/sweep.log gets one line per finished job (done/total, elapsed,
ETA); each job's own tqdm bar is in <out>/jobs/<job>/evaluate.log.

Usage:
    python safety/sweep.py --out safety/out_v2 --workers 9          # launch
    python safety/sweep.py --out safety/out_v2 --progress           # one-line status
    python safety/sweep.py --out safety/out_v2 --merge              # merge only
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENARIOS = ["dense", "out_of_odd", "arena", "adversarial", "onboard", "aggressive", "nominal", "flight"]
FILTERS = ["none", "coast", "coast_strict", "reach", "reach_strict", "fleet", "fleet_strict", "priority", "evade",
           "evade_hj"]
# rough relative cost, so the slow jobs start first
COST = {"dense": 4.0, "flight": 0.15}
FCOST = {"none": 0.3, "fleet": 1.6, "fleet_strict": 1.6, "evade": 1.4, "priority": 1.2, "evade_hj": 1.5}


def job_dir(out, sc, fn):
    return out / "jobs" / f"{sc}_{fn}"


EXTRA = []   # extra evaluate.py arguments (e.g. --reach segment), set from main()


def run_job(out, sc, fn, episodes, seconds, log):
    d = job_dir(out, sc, fn)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "results.json").exists():
        return sc, fn, 0.0, "cached"
    t0 = time.time()
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "safety/evaluate.py", "--episodes", str(episodes), "--seconds", str(seconds),
                        "--scenarios", sc, "--filters", fn, "--out", str(d.relative_to(ROOT)), "--save-episodes"] + EXTRA,
                       cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        (d / "error.txt").write_text(r.stderr)
        return sc, fn, time.time() - t0, "FAILED"
    return sc, fn, time.time() - t0, "ok"


def merge(out):
    results = {}
    for sc in SCENARIOS:
        for fn in FILTERS:
            f = job_dir(out, sc, fn) / "results.json"
            if f.exists():
                results.setdefault(sc, {})[fn] = json.loads(f.read_text())[sc][fn]
    (out / "results.json").write_text(json.dumps(results, indent=2))
    n = sum(len(v) for v in results.values())
    print(f"merged {n} (scenario, filter) results -> {out}/results.json")
    return results


def progress(out):
    jobs = [(sc, fn) for sc in SCENARIOS for fn in FILTERS]
    done = [j for j in jobs if (job_dir(out, *j) / "results.json").exists()]
    failed = [j for j in jobs if (job_dir(out, *j) / "error.txt").exists()]
    running = []
    for j in jobs:
        log = job_dir(out, *j) / "evaluate.log"
        if j in done or not log.exists():
            continue
        m = re.findall(r"(\d+)/(\d+) \[", log.read_text())
        if m:
            running.append(f"{j[0]}/{j[1]} {m[-1][0]}/{m[-1][1]}")
    print(f"{len(done)}/{len(jobs)} jobs done, {len(failed)} failed; running: " + (", ".join(running) or "none"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="safety/out_v2")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    ap.add_argument("--filters", nargs="*", default=FILTERS)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--reach", choices=["ball", "segment"], help="passed to evaluate.py")
    ap.add_argument("--evade-burn", type=float, help="passed to evaluate.py")
    ap.add_argument("--wall-growth", choices=["full", "restitution"], help="passed to evaluate.py")
    args = ap.parse_args()
    if args.wall_growth:
        EXTRA.extend(["--wall-growth", args.wall_growth])
    if args.reach:
        EXTRA.extend(["--reach", args.reach])
    if args.evade_burn is not None:
        EXTRA.extend(["--evade-burn", str(args.evade_burn)])
    out = ROOT / args.out
    if args.progress:
        return progress(out)
    if args.merge:
        return merge(out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = sorted(((sc, fn) for sc in args.scenarios for fn in args.filters),
                  key=lambda j: -COST.get(j[0], 1.0) * FCOST.get(j[1], 1.0))
    log = open(out / "sweep.log", "a", buffering=1)
    t0 = time.time()
    print(f"{time.strftime('%H:%M:%S')} {len(jobs)} jobs, {args.workers} workers, "
          f"{args.episodes} x {args.seconds:.0f} s episodes", file=log)
    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(run_job, out, sc, fn, args.episodes, args.seconds, log) for sc, fn in jobs]
        for f in as_completed(futs):
            sc, fn, dt, status = f.result()
            done += 1
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {done:2d}/{len(jobs)} {sc:12s} {fn:13s} {status:6s} "
                  f"{dt / 60:5.1f} min   elapsed {el / 60:5.1f} min   ETA ~{el / done * (len(jobs) - done) / 60:4.0f} min",
                  file=log)
    merge(out)
    print(f"SWEEP DONE in {(time.time() - t0) / 60:.1f} min", file=log)


if __name__ == "__main__":
    main()
