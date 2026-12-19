#!/usr/bin/env bash
# GPU job queue of the generalisation phase: one GPU job at a time (8 GB GPU), reorderable while it runs.
#   setsid nohup scripts/gen_queue.sh [PID_TO_WAIT_FOR] > runs/gen_queue.out 2>&1 &
# Runs the lines of runs/gen_queue.txt one after another; each line is a shell command, removed from the file before
# it starts. Lines starting with "!" are gates: if the command fails the runner halts (the rest of the queue stays).
# "#" lines are skipped; a line "STOP" ends the runner. With an empty queue the runner waits (polls every 30 s).
# Edit the queue only under the lock:  flock runs/gen_queue.lock -c 'echo "CMD" >> runs/gen_queue.txt'
set -uo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
Q=runs/gen_queue.txt
LOCK=runs/gen_queue.lock
LOG=runs/gen_queue.log
touch "$Q"
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG"; }

if [[ -n "${1:-}" ]]; then
  say "waiting for PID $1"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
  say "PID $1 exited"
fi
while true; do
  line=$(flock "$LOCK" -c "head -n1 '$Q'; tail -n +2 '$Q' > '$Q.tmp' && mv '$Q.tmp' '$Q'")
  if [[ -z "$line" ]]; then
    sleep 30
    continue
  fi
  [[ "$line" == \#* ]] && continue
  if [[ "$line" == "STOP" ]]; then say "STOP"; exit 0; fi
  gate=0
  if [[ "$line" == \!* ]]; then gate=1; line="${line:1}"; fi
  say "start: $line"
  bash -c "$line"
  rc=$?
  say "end (exit $rc): $line"
  if [[ $gate == 1 && $rc != 0 ]]; then say "HALT: gate failed"; exit 2; fi
done
