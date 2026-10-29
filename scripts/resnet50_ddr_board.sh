#!/bin/sh
# Issue #41 board protocol (docs/preregistration-resnet50-ddr.md): is the DDR
# dmc level a second, causal route into the ~33.5 ms ResNet50 call on an A72?
# The dmc devfreq is pinned (min_freq = max_freq) at 1320 and at 2736 MHz, and
# left at dmc_ondemand as a control, while the submitting process is pinned to
# CPUs 4-7 with the A72 cpufreq policy at the performance governor. sudo is
# used only to write dmc min_freq/max_freq and the policy4 governor, and to
# restore them (saved before the first change, restored on exit, success or
# failure). Run under one keeper ssh session with the user audio units stopped
# (scripts/kws_stage6_board.sh audio-stop / audio-restore), the #24 background.
#
#   probe                read-only capability dump (no sudo)
#   sudo-check           verify non-interactive sudo for exactly the needed writes
#   smoke                not data: 5 warm-up + 20 calls x 1 run per arm, then restore
#   schedule             the pre-registered arm order (seed 41)
#   run-all              detach: two passes of D2736, DO, D1320 / DO, D1320, D2736
#   status               progress of the detached run
#   restore              restore dmc min/max and the policy4 governor from the saved originals
#   arm <name> <dir> [benchmark.py args]   internal: one arm invocation
#   run-all-inner        internal
set -e
PY=.venv/bin/python
MODEL=artifacts/resnet50_rk3576.rknn
INPUT=artifacts/resnet50_input.npy
REFERENCE=artifacts/resnet50_reference.npy
BASIS=artifacts/resnet50_tolerance_justification.json
STATE=results_board_rn50_ddr
OUT=results_board_rn50_ddr_runs
SETTLE=30
SEED=41
ARMS="D1320 D2736 DO"
DMC=/sys/class/devfreq/dmc
POLICY=/sys/devices/system/cpu/cpufreq/policy4
DDR_LOW=1320000000
DDR_HIGH=2736000000
DDR_FLOOR=534000000           # the lowest dmc level: writing min_freq to it is always legal

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
no_benchmark() { pgrep -f "[s]cripts/benchmark.py" > /dev/null && fail "a benchmark is running" || true; }
sysfs_write() {   # $1: value, $2: file — the only writes this protocol makes, all via sudo -n.
  # Returns nonzero instead of exiting, so one failing arm cannot abort the schedule.
  echo "$1" | sudo -n tee "$2" > /dev/null || { echo "FAIL: cannot write $1 to $2" >&2; return 1; }
}

save_originals() {            # once, before the first change; plain files so restore needs no parser
  mkdir -p "$STATE"
  [ -f "$STATE/orig_dmc_min" ] || cat "$DMC/min_freq" > "$STATE/orig_dmc_min"
  [ -f "$STATE/orig_dmc_max" ] || cat "$DMC/max_freq" > "$STATE/orig_dmc_max"
  [ -f "$STATE/orig_cpu_governor" ] || cat "$POLICY/scaling_governor" > "$STATE/orig_cpu_governor"
}

dmc_pin() {       # $1: Hz; min to the floor first, so max can move down, then min up to the level
  sysfs_write "$DDR_FLOOR" "$DMC/min_freq" &&
  sysfs_write "$1" "$DMC/max_freq" &&
  sysfs_write "$1" "$DMC/min_freq"
}

dmc_unpin() {     # restore the saved original min/max (governor was never changed)
  sysfs_write "$DDR_FLOOR" "$DMC/min_freq" &&
  sysfs_write "$(cat "$STATE/orig_dmc_max")" "$DMC/max_freq" &&
  sysfs_write "$(cat "$STATE/orig_dmc_min")" "$DMC/min_freq"
}

restore() {       # best effort: every write is attempted even if an earlier one fails
  [ -f "$STATE/orig_dmc_min" ] || { echo "nothing saved; nothing to restore"; return 0; }
  sysfs_write "$DDR_FLOOR" "$DMC/min_freq" || true
  sysfs_write "$(cat "$STATE/orig_dmc_max")" "$DMC/max_freq" || true
  sysfs_write "$(cat "$STATE/orig_dmc_min")" "$DMC/min_freq" || true
  sysfs_write "$(cat "$STATE/orig_cpu_governor")" "$POLICY/scaling_governor" || true
  echo "RESTORED dmc $(cat "$DMC/min_freq")-$(cat "$DMC/max_freq") policy4 $(cat "$POLICY/scaling_governor")"
}

dmc_state() {     # $1: output JSON — governor, limits and cur_freq around each invocation
  $PY - "$1" <<'EOF'
import json, sys
from pathlib import Path
d = Path('/sys/class/devfreq/dmc')
read = lambda n: (d / n).read_text().strip() if (d / n).exists() else None
Path(sys.argv[1]).write_text(json.dumps({n: read(n) for n in (
    'governor', 'min_freq', 'max_freq', 'cur_freq', 'available_frequencies', 'available_governors')},
    indent=2) + '\n')
EOF
}

arm() {           # $1: arm, $2: output dir, then extra benchmark.py args.
  # Returns nonzero on any failure (set -e is suppressed when the caller tests
  # the result, so every step is chained explicitly): the registered protocol
  # logs a failed arm and continues the schedule, it never aborts it.
  case "$1" in
    D1320) hz=$DDR_LOW ;;
    D2736) hz=$DDR_HIGH ;;
    DO) hz="" ;;
    *) fail "unknown arm $1" ;;
  esac
  dir=$2
  shift 2
  mkdir -p "$dir"
  if [ -n "$hz" ]; then dmc_pin "$hz" || return 1; else dmc_unpin || return 1; fi
  sleep "$SETTLE"
  dmc_state "$dir/dmc_pre.json" || return 1
  if [ -n "$hz" ] && [ "$(cat "$DMC/cur_freq")" != "$hz" ]; then
    echo "FAIL: pin did not hold: cur_freq $(cat "$DMC/cur_freq"), wanted $hz (manipulation failure, arm not run)" >&2
    return 1
  fi
  $PY scripts/residency.py snapshot --out "$dir/residency_pre.json" &&
  $PY scripts/benchmark.py --backend rknn --model "$MODEL" --input "$INPUT" --reference "$REFERENCE" \
    --atol 0.06 --rtol 0 --tolerance-basis "$BASIS" --core-mask 0 --record-placement --cpus 4-7 --out "$dir" "$@" &&
  $PY scripts/residency.py snapshot --out "$dir/residency_post.json" &&
  $PY scripts/residency.py delta "$dir/residency_pre.json" "$dir/residency_post.json" --out "$dir/residency_delta.json" &&
  dmc_state "$dir/dmc_post.json"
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
  probe)
    cat "$DMC/governor" "$DMC/min_freq" "$DMC/max_freq" "$DMC/cur_freq" \
        "$DMC/available_frequencies" "$DMC/available_governors" \
        "$POLICY/scaling_governor" "$POLICY/scaling_available_governors"
    ;;
  sudo-check)
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable (needs a NOPASSWD entry for tee)"
    save_originals
    sysfs_write "$(cat "$STATE/orig_dmc_min")" "$DMC/min_freq"   # a no-op write proves the path works
    echo "SUDO_OK"
    ;;
  smoke)
    no_benchmark
    save_originals
    trap restore EXIT
    sysfs_write performance "$POLICY/scaling_governor"
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    for a in D1320 D2736 DO; do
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
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable; run sudo-check first"
    nohup "$0" run-all-inner > "$STATE/run_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/run_all.pid"
    echo "RUN_ALL_STARTED pid $(cat "$STATE/run_all.pid")"
    ;;
  run-all-inner)
    mkdir -p "$OUT"
    save_originals
    trap 'restore; log RESTORED' EXIT
    sysfs_write performance "$POLICY/scaling_governor"
    log "START seed $SEED arms '$ARMS' settle $SETTLE git $(git rev-parse HEAD)"
    schedule > "$OUT/schedule.txt"
    while read -r pass a; do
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
  restore)
    restore
    ;;
  arm)
    shift
    save_originals
    arm "$@"
    ;;
  *) echo "usage: $0 probe | sudo-check | smoke | schedule | run-all | status | restore" >&2
     exit 2 ;;
esac
