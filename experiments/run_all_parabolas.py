"""Run the six-camera pipeline (run_parabola.py) over every parabola, one after another.

Skips parabolas whose poses3d.csv exists. Per parabola the log is
logs/p<NN>_pipeline.log (stages), plus logs/p<NN>_detect_all.log and
logs/p<NN>_segment_all.log for the two long stages. The batch log
logs/batch_parabolas.log gets one line per finished parabola with its
duration and the ETA for the rest (scaled by 0g window length from the
parabolas already done).

Usage:
    caffeinate -i python experiments/run_all_parabolas.py > logs/batch_parabolas.out 2>&1 &
    python experiments/run_all_parabolas.py --progress        # status of every parabola
    tail -f logs/batch_parabolas.log                            # one line per parabola
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
LOGS = REPO / "logs"
BATCH = LOGS / "batch_parabolas.log"
STATE = LOGS / "batch_parabolas.json"


def table():
    t = json.loads((REPO / "rigs/vej02_parabolas.json").read_text())["parabolas"]
    return {p["parabola"]: p for p in t}


def done(n):
    return (REPO / f"output/p{n:02d}_multicam/poses3d.csv").exists()


def stage_of(n):
    """Last stage line in the parabola's pipeline log, with sub-progress from the long stages."""
    log = LOGS / f"p{n:02d}_pipeline.log"
    if not log.exists():
        return "pending"
    lines = [ln for ln in log.read_text().splitlines() if ln.startswith("==") or "DONE" in ln or "FAILED" in ln]
    last = lines[-1] if lines else "starting"
    if "PIPELINE DONE" in last:
        return "done"
    if last.startswith("== detect") or last.startswith("== segment"):
        sub = LOGS / f"p{n:02d}_{'detect' if 'detect' in last else 'segment'}_all.log"
        if sub.exists():
            tail = sub.read_text()[-3000:]
            m = re.findall(r"(\d+)%\|", tail) or re.findall(r"(\d+)/(\d+)", tail)
            if m:
                last += f" {m[-1] if isinstance(m[-1], str) else '/'.join(m[-1])}{'%' if isinstance(m[-1], str) else ''}"
    return last.strip("= ")


def progress():
    tb = table()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    for n in sorted(tb):
        s = "done" if done(n) else stage_of(n)
        dur = st.get(str(n), {}).get("minutes")
        print(f"p{n:02d} {tb[n]['half']} {tb[n]['ref_end_s'] - tb[n]['ref_start_s']:5.1f} s  {s}" +
              (f"  ({dur:.0f} min)" if dur else ""))
    if BATCH.exists():
        print("\n" + BATCH.read_text().strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parabolas", nargs="*", type=int, help="default: every parabola in rigs/vej02_parabolas.json")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args()
    if args.progress:
        return progress()
    tb = table()
    order = args.parabolas or sorted(tb)
    LOGS.mkdir(exist_ok=True)
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    log = open(BATCH, "a", buffering=1)
    todo = [n for n in order if not done(n)]
    print(f"{time.strftime('%Y-%m-%d %H:%M')} batch start: {len(todo)} parabolas to run {todo}", file=log)
    rate = None  # minutes per second of 0g window, from finished parabolas
    for k, n in enumerate(todo):
        win = tb[n]["ref_end_s"] - tb[n]["ref_start_s"]
        t0 = time.time()
        with open(LOGS / f"p{n:02d}_pipeline.log", "a") as fh:
            r = subprocess.run([PY, "experiments/run_parabola.py", "--parabola", str(n)], cwd=REPO,
                               stdout=fh, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        ok = r.returncode == 0 and done(n)
        if ok:
            st[str(n)] = {"minutes": round(mins, 1), "window_s": win}
            STATE.write_text(json.dumps(st, indent=1))
            rates = [v["minutes"] / v["window_s"] for v in st.values()]
            rate = sum(rates) / len(rates)
        left = [m for m in todo[k + 1:] if not done(m)]
        eta = sum(tb[m]["ref_end_s"] - tb[m]["ref_start_s"] for m in left) * rate / 60 if rate else None
        print(f"{time.strftime('%Y-%m-%d %H:%M')} p{n:02d} {'ok' if ok else 'FAILED'} in {mins:.0f} min "
              f"({win:.1f} s window); {len(left)} left" + (f", ETA ~{eta:.1f} h" if eta is not None else ""),
              file=log)
    print(f"{time.strftime('%Y-%m-%d %H:%M')} BATCH DONE", file=log)


if __name__ == "__main__":
    main()
