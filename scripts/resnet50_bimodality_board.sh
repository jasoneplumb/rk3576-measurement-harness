#!/bin/sh
# Issue #24 board protocol (docs/preregistration-resnet50-bimodality.md):
# single-context ResNet50 call time unpinned vs pinned to each CPU cluster,
# with the calling thread's CPU, its policy's frequency and the DDR/NPU devfreq
# recorded per call (outside the timed region). No sudo: affinity via sched_setaffinity, the
# governor stays ondemand and is recorded, never set. Run under one keeper ssh
# session with the user audio units stopped (scripts/kws_stage6_board.sh
# audio-stop / audio-restore), so the background matches Stage 6's.
#
#   smoke                not data: 5 warm-up + 20 calls x 1 run per arm
#   schedule             the pre-registered arm order (seed 24)
#   run-all              detach: two passes of U, A72, A53, A72c, 30 s settle each
#   status               progress of the detached run
#   arm <name> <dir> [benchmark.py args]   internal: one arm invocation
#   run-all-inner        internal
set -e
PY=.venv/bin/python
MODEL=artifacts/resnet50_rk3576.rknn
INPUT=artifacts/resnet50_input.npy
REFERENCE=artifacts/resnet50_reference.npy
BASIS=artifacts/resnet50_tolerance_justification.json
STATE=results_board_rn50_bimodality
OUT=results_board_rn50_bimodality_runs
SETTLE=30
SEED=24
ARMS="U A72 A53 A72c"

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
no_benchmark() { pgrep -f "[s]cripts/benchmark.py" > /dev/null && fail "a benchmark is running" || true; }

arm() {           # $1: arm, $2: output dir, then extra benchmark.py args
  case "$1" in
    U) flags="" ;;
    A72) flags="--cpus 4-7" ;;
    A53) flags="--cpus 0-3" ;;
    A72c) flags="--cpus 4-7 --warmup 0" ;;   # cold start: measured calls begin at the DDR level idle left
    *) fail "unknown arm $1" ;;
  esac
  dir=$2
  shift 2
  mkdir -p "$dir"
  $PY scripts/residency.py snapshot --out "$dir/residency_pre.json"
  # shellcheck disable=SC2086
  $PY scripts/benchmark.py --backend rknn --model "$MODEL" --input "$INPUT" --reference "$REFERENCE" \
    --atol 0.06 --rtol 0 --tolerance-basis "$BASIS" --core-mask 0 --record-placement $flags --out "$dir" "$@"
  $PY scripts/residency.py snapshot --out "$dir/residency_post.json"
  $PY scripts/residency.py delta "$dir/residency_pre.json" "$dir/residency_post.json" --out "$dir/residency_delta.json"
}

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
    no_benchmark
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    for a in U A72 A53; do
      arm "$a" "$d/$a" --warmup 5 --iterations 20 --repeats 1 > "$d.$a.log" 2>&1 || { tail -5 "$d.$a.log"; fail "smoke $a"; }
    done
    echo "SMOKE_DONE $d"
    ;;
  schedule)
    schedule
    ;;
  run-all)
    no_benchmark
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
      if arm "$a" "$OUT/p${pass}_$a" > "$OUT/p${pass}_$a.log" 2>&1; then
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
  arm)
    shift
    arm "$@"
    ;;
  *) echo "usage: $0 smoke | schedule | run-all | status" >&2
     exit 2 ;;
esac
