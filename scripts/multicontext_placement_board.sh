#!/bin/sh
# Issue #44 board protocol (docs/preregistration-multicontext-placement.md):
# the ResNet50 multicontext arm matrix UNPINNED in thread mode and in
# --processes mode, with per-request placement (--record-placement). No --cpus
# on purpose: the question is where EAS puts the contexts and whether that
# placement accounts for #17's slow thread-mode repeats. No sudo; governors
# uncontrolled. Run under one keeper ssh session with the user audio units
# stopped (scripts/kws_stage6_board.sh audio-stop / audio-restore), as #25 did.
# Self-contained on purpose: a committed protocol script is the record of what
# its pre-registered run executed, so it shares no code another protocol could
# later change.
#
#   smoke                not data: both modes, 5 warm-up + 20 requests x 1 repeat
#   schedule             the pre-registered mode order and seeds (seed 44)
#   run-all              detach: two passes of threads and processes, 30 s settle each
#   status               progress of the detached run
#   run-all-inner        internal
set -e
PY=.venv/bin/python
STATE=results_board_multicontext_placement
OUT=results_board_multicontext_placement_runs
SETTLE=30
SEED=44
MODES="threads processes"

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
idle() { pgrep -f "[m]ulticontext_experiment.py|[p]rocess_parallel_experiment.py" > /dev/null && fail "an engine is running" || true; }

invocation() {    # $1: mode, $2: output dir, $3: seed, then extra multicontext_experiment.py args
  mode=$1; dir=$2; seed=$3
  shift 3
  flag=""
  [ "$mode" = processes ] && flag="--processes"
  # shellcheck disable=SC2086
  $PY scripts/multicontext_experiment.py --model artifacts/resnet50_rk3576.rknn \
    --input artifacts/resnet50_input.npy --reference artifacts/resnet50_reference.npy \
    --atol 0.06 --rtol 0 --record-placement --seed "$seed" $flag --out "$dir" "$@"
}

schedule() {      # "pass mode seed" lines: each pass shuffles the modes with its own seed
  $PY - "$SEED" $MODES <<'EOF'
import random, sys
seed, modes = int(sys.argv[1]), sys.argv[2:]
for p in (1, 2):
    order = list(modes)
    random.Random(seed * 10 + p).shuffle(order)
    for m in order:
        print(p, m, seed * 1000 + p * 10 + modes.index(m))
EOF
}

mkdir -p "$STATE"
case "${1:-}" in
  smoke)
    idle
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    for m in $MODES; do
      invocation "$m" "$d/$m" 1 --warmup 5 --requests 20 --repeats 1 > "$d.$m.log" 2>&1 \
        || { tail -5 "$d.$m.log"; fail "smoke $m"; }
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
    log "START seed $SEED modes '$MODES' settle $SETTLE git $(git rev-parse HEAD)"
    schedule > "$OUT/schedule.txt"
    while read -r pass m seed; do
      sleep "$SETTLE"
      log "INVOCATION_START p$pass $m seed $seed"
      if invocation "$m" "$OUT/p${pass}_$m" "$seed" > "$OUT/p${pass}_$m.log" 2>&1; then
        log "INVOCATION_END p$pass $m ok"
      else
        log "INVOCATION_END p$pass $m FAILED (see p${pass}_$m.log)"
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
