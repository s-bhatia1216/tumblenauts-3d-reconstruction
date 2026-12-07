#!/bin/zsh
# Pause / resume / inspect the six-camera batch (run_all_parabolas.py) without losing its place.
# pause  -> SIGSTOP the whole process group (batch runner, run_parabola, segmenter, ffmpeg); nothing is lost
# resume -> SIGCONT the same group; it continues from the exact instruction it stopped at
# status -> process states (T = paused, R/S = running) and the progress table
set -e
PID=$(pgrep -f "experiments/run_all_parabolas.py" | head -n1 || true)
[[ -z "$PID" ]] && { echo "batch not running"; exit 1; }
PGID=$(ps -o pgid= -p "$PID" | tr -d ' ')
case "$1" in
  pause)  kill -STOP -- "-$PGID" && echo "paused group $PGID (resume with: $0 resume)";;
  resume) kill -CONT -- "-$PGID" && echo "resumed group $PGID";;
  status) ps -o pid,stat,etime,%cpu,command -g "$PGID" | cut -c1-110; echo
          /Users/sonalbhatia/miniconda3/envs/tumblenauts/bin/python experiments/run_all_parabolas.py --progress;;
  *) echo "usage: $0 pause|resume|status"; exit 2;;
esac
