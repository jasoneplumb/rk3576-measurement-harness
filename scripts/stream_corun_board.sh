#!/bin/sh
# Issue #20 board protocol (docs/preregistration-stream-corun.md): STREAM on
# the A72 cluster co-running with the ResNet50 NPU workload, whose submitter
# is pinned to the A53 cluster (#24). No sudo: affinity via sched_setaffinity,
# every governor uncontrolled and recorded. Run under one keeper ssh session
# with the user audio units stopped (scripts/kws_stage6_board.sh audio-stop /
# audio-restore), as #24 did.
#
#   smoke                not data: every arm once with shortened counts
#   schedule             the pre-registered arm order (seed 20)
#   run-all              detach: two passes of S N V CS CN CV, 30 s settle each
#   status               progress of the detached run
#   run-all-inner        internal
set -e
PY=.venv/bin/python
STATE=results_board_stream_corun
OUT=results_board_stream_corun_runs
SETTLE=30
SEED=20
ARMS="S N V CS CN CV"

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
idle() { pgrep -f "[s]cripts/benchmark.py|[a]rtifacts/stream|[r]knn_benchmark" > /dev/null && fail "a workload is running" || true; }

schedule() {      # "pass arm" lines: each pass shuffles the arms with its own seed
  $PY - "$SEED" $ARMS <<'EOF'
import random, sys
seed, arms = int(sys.argv[1]), sys.argv[2:]
for p in (1, 2):
    order = list(arms)
    random.Random(seed * 10 + p).shuffle(order)
    for a in order:
        print(p, a)
EOF
}

mkdir -p "$STATE"
case "${1:-}" in
  smoke)
    idle
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    for a in $ARMS; do
      $PY scripts/stream_corun.py --mode arm --arm "$a" --smoke --out "$d/$a" > "$d.$a.log" 2>&1 \
        || { tail -5 "$d.$a.log"; fail "smoke $a"; }
    done
    echo "SMOKE_DONE $d"
    ;;
  schedule)
    schedule
    ;;
  run-all)
    idle
    [ ! -e "$OUT" ] || fail "$OUT exists; archive it first"
    nohup "$0" run-all-inner > "$STATE/run_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/run_all.pid"
    echo "RUN_ALL_STARTED pid $(cat "$STATE/run_all.pid")"
    ;;
  run-all-inner)
    mkdir -p "$OUT"
    log "START seed $SEED arms '$ARMS' settle $SETTLE git $(git rev-parse HEAD)"
    schedule > "$OUT/schedule.txt"
    while read -r pass a; do
      sleep "$SETTLE"
      log "ARM_START p$pass $a"
      if $PY scripts/stream_corun.py --mode arm --arm "$a" --out "$OUT/p${pass}_$a" > "$OUT/p${pass}_$a.log" 2>&1; then
        log "ARM_END p$pass $a ok"
      else
        log "ARM_END p$pass $a FAILED (see p${pass}_$a.log)"
      fi
    done < "$OUT/schedule.txt"
    log DONE
    ;;
  status)
    tail -n "${2:-5}" "$STATE/progress.log" 2>/dev/null || echo "no progress yet"
    if [ -s "$STATE/run_all.pid" ] && kill -0 "$(cat "$STATE/run_all.pid")" 2>/dev/null; then
      echo "run_all alive"
    else echo "run_all not running"; fi
    ;;
  *) echo "usage: $0 smoke | schedule | run-all | status" >&2
     exit 2 ;;
esac
