#!/bin/sh
# Board side of the consolidated ROCK 4D baseline (issue #107). Every session
# parameter comes from the committed configuration (configs/baseline-rock4d.json),
# read through scripts/baseline_analyze.py cfg; nothing is set here.
#
#   preflight             refuse unless: no other project's process runs, the
#                         tracked tree is clean, every pinned artifact hashes as
#                         configured, and no arm is in flight
#   arm-start <pass> <arm>  launch one arm detached (scripts/baseline_load.py run)
#   arm-wait  <pass> <arm>  wait for it to exit; fail unless its record is complete
#   arm-stop  <pass> <arm>  terminate an arm (abort path only)
#   golden                the default latency protocol (scripts/benchmark.py:
#                         warm-up + iterations x repeats, an invocation plus a
#                         repeat) for each load arm. A validation failure is a
#                         recorded result, not an error of this script
#   vendor                the unmodified vendor rknn_benchmark on each load arm
#   versions              software versions -> <results>/versions.json
#   boot                  boot time, uptime, power-key events this boot
#
# The arms need no ssh while they run: each records its own boundaries on the
# board clocks. The board is shared: an arm records `pgrep` for the other
# project's processes before and after itself, and preflight refuses while any
# run. That project's users and files are never touched.
set -u
CONFIG=${BASELINE_CONFIG:-configs/baseline-rock4d.json}
[ -f "$CONFIG" ] || { echo "run from the harness checkout: $CONFIG missing" >&2; exit 2; }
ROOT=$(pwd)
PY0=${PY0:-python3}                       # stdlib-only configuration reads
case "$CONFIG" in /*) CONFIG_ABS=$CONFIG ;; *) CONFIG_ABS=$ROOT/$CONFIG ;; esac
cfg() { PYTHONPATH="$ROOT/scripts" "$PY0" "$ROOT/scripts/baseline_analyze.py" cfg "$1" --config "$CONFIG_ABS"; }
PY=${PY:-$(cfg board.python)}
OUT=${BASELINE_OUT:-$(cfg board.results)}
mkdir -p "$OUT"

fail() { echo "FAIL: $*" >&2; exit 1; }
log() { echo "$(date -u +%FT%T.%3NZ) $*" >> "$OUT/progress.log"; }
inflight() { ls "$OUT"/*.inflight > /dev/null 2>&1; }
# A finished arm that nobody has reaped yet still answers kill -0.
alive() { kill -0 "$1" 2> /dev/null && [ "$(sed 's/.*) //' "/proc/$1/stat" 2> /dev/null | cut -c1)" != Z ]; }
clear_marker() { rm -f "${OUT:?}/${1:?}.inflight"; }

case "${1:-}" in
  preflight)
    BASELINE_FOREIGN=$(cfg board.foreign_process_pattern); export BASELINE_FOREIGN
    m=$(pgrep -af "$BASELINE_FOREIGN" | grep -Ev '^[0-9]+ \[[^]]*\]$' || true)
    [ -z "$m" ] || fail "another project's processes are running: $m"
    [ -z "$(git status --porcelain)" ] || fail "tracked tree is not clean: $(git status --porcelain | head -5)"
    inflight && fail "an arm is in flight: $(ls "$OUT"/*.inflight)"
    PYTHONPATH=scripts "$PY" scripts/baseline_load.py verify --config "$CONFIG" || fail "pinned artifacts differ"
    echo "PREFLIGHT_OK commit $(git rev-parse HEAD)"
    ;;
  arm-start)
    [ -n "${3:-}" ] || fail "arm-start needs <pass> <arm>"
    tag="p$2_$3"
    inflight && fail "an arm is in flight: $(ls "$OUT"/*.inflight)"
    [ ! -e "$OUT/$tag" ] || fail "$OUT/$tag exists; a window is never overwritten"
    mkdir -p "$OUT/$tag"
    PYTHONPATH=scripts nohup "$PY" scripts/baseline_load.py run --pass "$2" --arm "$3" \
      --out "$OUT/$tag" --config "$CONFIG" > "$OUT/$tag.log" 2>&1 < /dev/null &
    echo $! > "$OUT/$tag.inflight"
    log "ARM_START $tag pid $!"
    echo "ARM_STARTED $tag pid $!"
    ;;
  arm-wait)
    [ -n "${3:-}" ] || fail "arm-wait needs <pass> <arm>"
    tag="p$2_$3"
    [ -s "$OUT/$tag.inflight" ] || fail "$tag is not in flight"
    pid=$(cat "$OUT/$tag.inflight")
    limit=$(cfg window.arm_wait_timeout_s); waited=0
    while alive "$pid"; do
      [ "$waited" -lt "$limit" ] || fail "$tag still running after $limit s; arm-stop it"
      sleep 2; waited=$((waited + 2))
    done
    clear_marker "$tag"
    if [ -s "$OUT/$tag/arm.json" ]; then log "ARM_END $tag ok"; echo "ARM_DONE $tag ok"
    else log "ARM_END $tag INCOMPLETE"; tail -n 5 "$OUT/$tag.log" >&2; fail "$tag left no arm.json"; fi
    ;;
  arm-stop)
    [ -n "${3:-}" ] || fail "arm-stop needs <pass> <arm>"
    tag="p$2_$3"
    if [ -s "$OUT/$tag.inflight" ]; then
      pid=$(cat "$OUT/$tag.inflight")
      kill "$pid" 2> /dev/null; sleep 2; kill -9 "$pid" 2> /dev/null
      clear_marker "$tag"
    fi
    log "ARM_STOP $tag"; echo "ARM_STOPPED $tag"
    ;;
  golden)
    inflight && fail "an arm is in flight"
    for arm in $(cfg load_arms); do
      for suffix in $(cfg golden_suffixes); do
        [ "$suffix" = - ] && suffix=
        d="$OUT/golden_$arm$suffix"
        [ ! -e "$d" ] || fail "$d exists; a run is never overwritten"
        PYTHONPATH=scripts "$PY" scripts/benchmark.py --backend rknn \
          --model "$(cfg "arms.$arm.model")" --input "$(cfg golden.input)" \
          --reference "$(cfg golden.reference)" --tolerance-basis "$(cfg golden.tolerance_basis)" \
          --atol "$(cfg golden.atol)" --rtol "$(cfg golden.rtol)" \
          --warmup "$(cfg golden.warmup)" --iterations "$(cfg golden.iterations)" \
          --repeats "$(cfg golden.repeats)" --core-mask "$(cfg load.core_mask)" \
          --cpus "$(cfg load.cpus)" --out "$d" > "$d.log" 2>&1
        rc=$?
        log "GOLDEN $arm$suffix exit $rc"
        echo "GOLDEN_DONE $arm$suffix exit $rc (non-zero = output validation failed; see $d.log)"
      done
    done
    ;;
  vendor)
    inflight && fail "an arm is in flight"
    bin=$(cfg vendor.binary); [ -x "$bin" ] || fail "$bin missing; scripts/build_rknn_benchmark.sh"
    lib=$(cfg vendor.ld_library_path); cpus=$(cfg load.cpus)
    loops=$(cfg vendor.loops); mask=$(cfg vendor.core_mask_arg)
    for arm in $(cfg load_arms); do
      d="$OUT/vendor_$arm"
      [ ! -e "$d" ] || fail "$d exists; a run is never overwritten"
      mkdir -p "$d"                         # the binary writes rt_output*.npy into its cwd
      model=$(cfg "arms.$arm.model")
      ( cd "$d" && LD_LIBRARY_PATH=$lib taskset -c "$cpus" "$ROOT/$bin" "$ROOT/$model" '' "$loops" "$mask" ) \
        > "$OUT/vendor_$arm.log" 2>&1
      log "VENDOR $arm exit $?"
      echo "VENDOR_DONE $arm: $(grep 'Avg Time' "$OUT/vendor_$arm.log" || echo 'no average line')"
    done
    ;;
  versions)
    PYTHONPATH=scripts "$PY" scripts/baseline_load.py versions --out "$OUT/versions.json" --config "$CONFIG"
    ;;
  boot)
    echo "boot_s $(uptime -s)"
    echo "uptime $(uptime -p)"
    echo "now_utc $(date -u +%FT%T.%3NZ)"
    echo "power_key_events $(sudo -n journalctl -b 0 --no-pager 2> /dev/null | grep -ci 'power key')"
    ;;
  *) echo "usage: $0 preflight | arm-start <pass> <arm> | arm-wait <pass> <arm> | arm-stop <pass> <arm> | golden | vendor | versions | boot" >&2
     exit 2 ;;
esac
