#!/bin/sh
# Issue #104 board protocol (docs/preregistration-limits.md): per-call limits by
# clock manipulation. Per clock cell, the NPU devfreq, the DDR devfreq (dmc) and
# the A72 cpufreq policy (policy4) are pinned min = max; every invocation of
# artifacts/rknn_phase_probe in the cell then runs with its submitter pinned by
# taskset. Before and after every invocation the three requested levels
# (cur/min/max) and one SoC thermal zone are snapshotted. Cell order and the
# order inside each cell come from a seed (scripts/limits_analyze.py schedule).
# Timing invocations run with COLLECT_PERF off; perf-on invocations exist only at
# the reference cell, as the perturbed run_duration diagnostic.
#
# A measured run first runs a correctness preflight at the reference cell: every
# workload, normal and zero-copy I/O, a few calls each. If any output fails its
# reference check the run is refused (the runtime can return success on an input
# it did not consume, #105 smoke), and every clock is restored.
#
# The board is shared. While another project's processes run (pgrep -af "$FOREIGN",
# default 'cg_|cg-ground|cg-run': commonground-device-bringup), a measured run refuses to
# start, and every clock snapshot records the match list, so an invocation that
# overlaps one is void. Kernel threads ("PID [name]") are excluded: the board's
# [blkcg_punt_bio] always matches 'cg_'. That project's users and files are never touched.
#
# Governors are never changed: min = max leaves each governor one choice. sudo
# is used only to write NPU/dmc min_freq/max_freq and policy4 scaling_min_freq/
# scaling_max_freq, and to restore them. Originals are saved before the first
# write; every pinning path restores them on exit (trap), success or failure.
#
#   probe                 read-only capability dump (no sudo)
#   sudo-check            verify non-interactive sudo with a no-op write
#   build                 build the probe on the board (scripts/build_rknn_phase_probe.sh)
#   smoke                 NOT DATA: short perf-off invocations for the manipulation checks, then restore
#   preflight             the measured run's correctness preflight on its own (pins the reference, restores)
#   schedule              the registered invocation order
#   run-all               detach: both passes (refuses if $OUT exists)
#   resume                detach: continue $OUT's schedule after a reboot (see run_schedule)
#   status                progress of the detached run
#   restore               restore every saved clock and print the restored state
#   run-all-inner         internal
#
# Environment overrides (defaults are the ROCK 4D's paths; tests use a fake sysfs):
#   NPU DMC POLICY POLICY0 THERMAL STATE OUT PY PROBE STREAM TASKSET SETTLE SEED PREREG FOREIGN
set -e
PY=${PY:-python3}
PROBE=${PROBE:-artifacts/rknn_phase_probe}
TASKSET=${TASKSET:-taskset}
STREAM=${STREAM:-artifacts/stream}
STATE=${STATE:-results_board_limits}
OUT=${OUT:-results_board_limits_runs}
NPU=${NPU:-/sys/class/devfreq/27700000.npu}
DMC=${DMC:-/sys/class/devfreq/dmc}
POLICY=${POLICY:-/sys/devices/system/cpu/cpufreq/policy4}
POLICY0=${POLICY0:-/sys/devices/system/cpu/cpufreq/policy0}
THERMAL=${THERMAL:-/sys/class/thermal/thermal_zone0}     # soc-thermal on this board
SETTLE=${SETTLE:-10}
SEED=${SEED:-104}
PREREG=${PREREG:-docs/preregistration-limits.md}   # must be tracked before any measured run
FOREIGN=${FOREIGN:-'cg_|cg-ground|cg-run'}          # another project's processes (operator rule, #105)
export FOREIGN                # read from the environment, never argv, so no checker matches itself
NPU_FLOOR=300000000           # the lowest level of each domain: writing min to it is always legal
DDR_FLOOR=534000000
CPU_FLOOR=408000

fail() { echo "FAIL: $1" >&2; exit 1; }
registered() {    # a measured run needs the pre-registration committed in this checkout
  git ls-files --error-unmatch "$PREREG" > /dev/null 2>&1 ||
    fail "$PREREG is not committed here; a measured run needs the merged pre-registration (#104 Phase 2)"
}
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
alone() {         # a measured run refuses to start while another project's processes run
  m=$(pgrep -af "$FOREIGN" | grep -Ev '^[0-9]+ \[[^]]*\]$' || true)
  [ -z "$m" ] || fail "another project's processes are running (pgrep -af \$FOREIGN): $m"
}
idle() { pgrep -f "[r]knn_phase_probe|[s]cripts/benchmark.py|[a]rtifacts/stream|[r]knn_benchmark" > /dev/null \
           && fail "a workload is running" || true; }
sysfs_write() {   # $1: value, $2: file. Returns nonzero instead of exiting (a failed cell never aborts the run).
  echo "$1" | sudo -n tee "$2" > /dev/null || { echo "FAIL: cannot write $1 to $2" >&2; return 1; }
}

save_originals() {            # once, before the first change; plain files so restore needs no parser
  mkdir -p "$STATE"
  [ -f "$STATE/orig_npu_min" ] || cat "$NPU/min_freq" > "$STATE/orig_npu_min"
  [ -f "$STATE/orig_npu_max" ] || cat "$NPU/max_freq" > "$STATE/orig_npu_max"
  [ -f "$STATE/orig_dmc_min" ] || cat "$DMC/min_freq" > "$STATE/orig_dmc_min"
  [ -f "$STATE/orig_dmc_max" ] || cat "$DMC/max_freq" > "$STATE/orig_dmc_max"
  [ -f "$STATE/orig_cpu_min" ] || cat "$POLICY/scaling_min_freq" > "$STATE/orig_cpu_min"
  [ -f "$STATE/orig_cpu_max" ] || cat "$POLICY/scaling_max_freq" > "$STATE/orig_cpu_max"
}

pin_range() {     # $1: min file, $2: max file, $3: floor, $4: level. min to the floor first, so max can move
  sysfs_write "$3" "$1" && sysfs_write "$4" "$2" && sysfs_write "$4" "$1"   # either way, then min up to it
}

pin() {           # $1 NPU MHz, $2 DDR MHz, $3 A72 MHz
  pin_range "$NPU/min_freq" "$NPU/max_freq" "$NPU_FLOOR" "$(($1 * 1000000))" &&
  pin_range "$DMC/min_freq" "$DMC/max_freq" "$DDR_FLOOR" "$(($2 * 1000000))" &&
  pin_range "$POLICY/scaling_min_freq" "$POLICY/scaling_max_freq" "$CPU_FLOOR" "$(($3 * 1000))"
}

pins_hold() {     # $1 NPU MHz, $2 DDR MHz, $3 A72 MHz: the requested levels read back in cur_freq
  [ "$(cat "$NPU/cur_freq")" = "$(($1 * 1000000))" ] &&
  [ "$(cat "$DMC/cur_freq")" = "$(($2 * 1000000))" ] &&
  [ "$(cat "$POLICY/scaling_cur_freq")" = "$(($3 * 1000))" ]
}

restored_state() {
  echo "RESTORED npu $(cat "$NPU/min_freq")-$(cat "$NPU/max_freq") cur $(cat "$NPU/cur_freq")" \
       "| dmc $(cat "$DMC/min_freq")-$(cat "$DMC/max_freq") cur $(cat "$DMC/cur_freq")" \
       "| policy4 $(cat "$POLICY/scaling_governor") $(cat "$POLICY/scaling_min_freq")-$(cat "$POLICY/scaling_max_freq")" \
       "cur $(cat "$POLICY/scaling_cur_freq")"
}

restore() {       # best effort: every write is attempted even if an earlier one fails
  [ -f "$STATE/orig_npu_min" ] || { echo "nothing saved; nothing to restore"; restored_state; return 0; }
  sysfs_write "$NPU_FLOOR" "$NPU/min_freq" || true
  sysfs_write "$(cat "$STATE/orig_npu_max")" "$NPU/max_freq" || true
  sysfs_write "$(cat "$STATE/orig_npu_min")" "$NPU/min_freq" || true
  sysfs_write "$DDR_FLOOR" "$DMC/min_freq" || true
  sysfs_write "$(cat "$STATE/orig_dmc_max")" "$DMC/max_freq" || true
  sysfs_write "$(cat "$STATE/orig_dmc_min")" "$DMC/min_freq" || true
  sysfs_write "$CPU_FLOOR" "$POLICY/scaling_min_freq" || true
  sysfs_write "$(cat "$STATE/orig_cpu_max")" "$POLICY/scaling_max_freq" || true
  sysfs_write "$(cat "$STATE/orig_cpu_min")" "$POLICY/scaling_min_freq" || true
  restored_state
}

on_exit() { restore; [ -d "$STATE" ] && log RESTORED || true; }
guard() {         # every pinning path: restore on exit, including a signal
  save_originals
  trap on_exit EXIT
  trap 'exit 130' INT TERM HUP
}

clocks_json() {   # $1: output JSON. Requested levels of all three domains, A53 policy, one thermal zone,
  # the boot id, and the foreign-process check (None if pgrep could not run: the analyzer voids it).
  "$PY" - "$1" "$NPU" "$DMC" "$POLICY" "$POLICY0" "$THERMAL" <<'EOF'
import json, os, re, subprocess, sys, time
from pathlib import Path
out, npu, dmc, pol, pol0, thermal = sys.argv[1:]
def read(d, names):
    return {n: ((Path(d) / n).read_text().strip() if (Path(d) / n).exists() else None) for n in names}
dev = ('governor', 'min_freq', 'max_freq', 'cur_freq')
cpu = ('scaling_governor', 'scaling_min_freq', 'scaling_max_freq', 'scaling_cur_freq')
t = read(thermal, ('type', 'temp'))
boot = Path('/proc/sys/kernel/random/boot_id')
try:
    r = subprocess.run(['pgrep', '-af', os.environ['FOREIGN']], capture_output=True, text=True)
    foreign = ([ln for ln in r.stdout.splitlines() if ln.strip() and not re.fullmatch(r'\d+ \[[^\]]*\]', ln)]
               if r.returncode in (0, 1) else None)      # kernel threads excluded, as in alone()
except (OSError, KeyError):
    foreign = None
Path(out).write_text(json.dumps({'npu': read(npu, dev), 'ddr': read(dmc, dev), 'a72': read(pol, cpu),
                                 'a53': read(pol0, cpu), 'soc_thermal_type': t['type'],
                                 'soc_temp_mc': int(t['temp']) if t['temp'] else None,
                                 'boot_id': boot.read_text().strip() if boot.exists() else None,
                                 'foreign_pattern': os.environ.get('FOREIGN'), 'foreign_processes': foreign,
                                 'clock_monotonic_s': time.monotonic()}, indent=2) + '\n')
EOF
}

provenance_json() {   # $1: output JSON, $2: workload, $3: corun (true/false), $4: schedule line
  "$PY" - "$1" "$2" "$3" "$4" "$PROBE" "$PREREG" <<'EOF'
import hashlib, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, 'scripts')
from limits_analyze import WORKLOADS
out, w, corun, line, probe, prereg = sys.argv[1:]
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else None
git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True).stdout.strip()
wl = WORKLOADS[w]
Path(out).write_text(json.dumps({
    'schedule_line': line, 'workload': w, 'corun': corun == 'true',
    'git_commit': git('rev-parse', 'HEAD') or None, 'git_dirty': bool(git('status', '--porcelain')),
    'preregistration': prereg, 'preregistration_blob': git('rev-parse', f'HEAD:{prereg}') or None,
    'model_file': wl['model'], 'model_sha256': h(wl['model']), 'input_sha256': h(wl['input']),
    'reference_sha256': h(wl['reference']), 'tolerance_basis_sha256': h(wl['basis']) if 'basis' in wl else None,
    'probe_sha256': h(probe), 'probe_provenance': json.loads(Path(probe + '.provenance.json').read_text())
    if Path(probe + '.provenance.json').exists() else None,
    'runtime_library_sha256': h('/usr/lib/librknnrt.so'),
    'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    if Path('/proc/sys/kernel/random/boot_id').exists() else None}, indent=2) + '\n')
EOF
}

invocation() {    # $1 dir, $2 workload, $3 io, $4 perf, $5 variant, $6 schedule line, then extra probe args.
  # Returns nonzero on failure (the caller logs it and continues the schedule).
  dir=$1 wl=$2 io=$3 perf=$4 variant=$5 line=$6
  shift 6
  case "$variant" in
    main) cpus=4-7; corun=false ;;
    q2_alone) cpus=0-3; corun=false ;;
    q2_corun) cpus=0-3; corun=true ;;
    *) echo "unknown variant $variant" >&2; return 1 ;;
  esac
  mkdir -p "$dir"
  provenance_json "$dir/provenance.json" "$wl" "$corun" "$line" || return 1
  # shellcheck disable=SC2046  # workload-args is a word list by design
  set -- $("$PY" scripts/limits_analyze.py workload-args "$wl") --io "$io" --perf "$perf" --core-mask 0 \
         --out "$dir/samples.jsonl" --meta "$dir/meta.json" "$@"
  if [ "$corun" = true ]; then     # STREAM on the A72 cluster, as #20; started first, stopped after the probe
    ( while [ ! -e "$dir/stream_stop" ]; do
        OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 4-7 "$STREAM" >> "$dir/stream.txt" 2>&1 || break
      done ) &
    stream_loop=$!
    sleep 3
  fi
  clocks_json "$dir/clocks_pre.json" &&
  $TASKSET -c "$cpus" "$PROBE" "$@" > "$dir/probe.log" 2>&1
  rc=$?
  clocks_json "$dir/clocks_post.json" || rc=1
  if [ "$corun" = true ]; then touch "$dir/stream_stop"; wait "$stream_loop" || true; fi
  return $rc
}

preflight() {     # $1: output root. Any incorrect reference-cell output refuses the measured run.
  # shellcheck disable=SC2046  # "npu ddr cpu" is a word list by design
  set -- "$1" $("$PY" scripts/limits_analyze.py reference)
  root=$1/preflight npu=$2 ddr=$3 cpu=$4
  cell="N${npu}_D${ddr}_C${cpu}"
  log "PREFLIGHT $cell"
  pin "$npu" "$ddr" "$cpu" || fail "preflight: pin write failed; refusing the measured run"
  sleep "$SETTLE"
  pins_hold "$npu" "$ddr" "$cpu" || fail "preflight: the reference pin did not hold; refusing the measured run"
  for w in $("$PY" scripts/limits_analyze.py workloads); do
    for io in normal zerocopy; do
      id="preflight_${w}_$io"
      if ! invocation "$root/$id" "$w" "$io" off main "0 $cell $npu $ddr $cpu $w $io off main $id" \
             --warmup 2 --iterations 5 --repeats 1 < /dev/null; then
        log "PREFLIGHT_FAILED $id"
        fail "preflight: $w ($io) failed its reference check (see $root/$id/probe.log); refusing the measured run"
      fi
    done
  done
  log "PREFLIGHT_OK"
}

run_schedule() {  # $1: schedule file, $2: output root, then extra probe args (smoke counts)
  # Resumable: $root/invocations.log records every INV_END. An invocation that already ended (ok or
  # FAILED) is never run again; a failed one stays failed. One whose directory exists without an
  # INV_END was cut off (the board lost power or rebooted): it is void, its directory moves to
  # $root/void/, and it runs again. A cell is pinned and settled before its first invocation still to run.
  sched=$1 root=$2
  shift 2
  last=""
  touch "$root/invocations.log"
  while read -r pass cell npu ddr cpu wl io perf variant id; do
    line="$pass $cell $npu $ddr $cpu $wl $io $perf $variant $id"
    grep -q "^INV_END $id " "$root/invocations.log" && continue
    if [ -e "$root/$id" ]; then
      mkdir -p "$root/void"
      mv "$root/$id" "$root/void/$id.$(date -u +%Y%m%dT%H%M%SZ)"
      log "INV_VOID $id: cut off without an INV_END (moved to void/); runs again"
    fi
    if [ "$cell" != "$last" ]; then
      last=$cell
      log "CELL p$pass $cell"
      cell_ok=1
      if ! pin "$npu" "$ddr" "$cpu"; then cell_ok=0; log "CELL_FAILED p$pass $cell: pin write failed"; fi
      sleep "$SETTLE"
      if [ $cell_ok = 1 ] && ! pins_hold "$npu" "$ddr" "$cpu"; then
        cell_ok=0
        log "CELL_FAILED p$pass $cell: pin did not hold (npu $(cat "$NPU/cur_freq") ddr $(cat "$DMC/cur_freq") cpu $(cat "$POLICY/scaling_cur_freq")); manipulation failure, cell not run"
      fi
    fi
    if [ $cell_ok = 0 ]; then log "INV_SKIPPED $id"; continue; fi
    if invocation "$root/$id" "$wl" "$io" "$perf" "$variant" "$line" "$@" < /dev/null; then
      end="INV_END $id ok"
    else
      end="INV_END $id FAILED (see $root/$id/probe.log)"
    fi
    echo "$end" >> "$root/invocations.log"
    log "$end"
  done < "$sched"
}

schedule() {
  "$PY" scripts/limits_analyze.py schedule --seed "$SEED"
}

smoke_schedule() {   # NOT DATA. Perf-off timing for every manipulation check and each anchor's purity:
  # the anchors at NPU 300, DDR 534 and A72 1008 (each against the reference), the memory anchor at DDR 1320;
  # at the reference, every workload in normal and zero-copy I/O (perf off) and once with perf on.
  for w in sync compute memory datamove; do
    echo "0 N300_D2736_C2208 300 2736 2208 $w normal off main smoke_N300_$w"
    echo "0 N950_D534_C2208 950 534 2208 $w normal off main smoke_D534_$w"
    echo "0 N950_D2736_C1008 950 2736 1008 $w normal off main smoke_C1008_$w"
  done
  echo "0 N950_D1320_C2208 950 1320 2208 memory normal off main smoke_D1320_memory"
  for w in $("$PY" scripts/limits_analyze.py workloads); do
    echo "0 N950_D2736_C2208 950 2736 2208 $w normal off main smoke_ref_${w}"
    echo "0 N950_D2736_C2208 950 2736 2208 $w zerocopy off main smoke_ref_${w}_zc"
    echo "0 N950_D2736_C2208 950 2736 2208 $w normal on main smoke_ref_${w}_perf"
  done
}

mkdir -p "$STATE"
case "${1:-}" in
  probe)
    for f in governor min_freq max_freq cur_freq available_frequencies; do echo "npu $f: $(cat "$NPU/$f")"; done
    for f in governor min_freq max_freq cur_freq available_frequencies; do echo "dmc $f: $(cat "$DMC/$f")"; done
    for f in scaling_governor scaling_min_freq scaling_max_freq scaling_cur_freq; do
      echo "policy4 $f: $(cat "$POLICY/$f")"; done
    echo "thermal $(cat "$THERMAL/type"): $(cat "$THERMAL/temp")"
    ;;
  sudo-check)
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable"
    save_originals
    sysfs_write "$(cat "$STATE/orig_npu_max")" "$NPU/max_freq"   # a no-op write proves the path works
    echo "SUDO_OK"
    ;;
  build)
    sh scripts/build_rknn_phase_probe.sh
    ;;
  smoke)
    idle
    [ -x "$PROBE" ] || fail "$PROBE missing; run '$0 build' first"
    guard
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$d"
    smoke_schedule | sort -s -k2,2 > "$d/schedule.txt"     # group by cell: one pin per cell
    run_schedule "$d/schedule.txt" "$d" --warmup 5 --iterations 20 --repeats 1
    "$PY" scripts/limits_analyze.py summarize "$d"
    echo "SMOKE_DONE $d (NOT DATA)"
    ;;
  preflight)
    idle
    [ -x "$PROBE" ] || fail "$PROBE missing; run '$0 build' first"
    guard
    preflight "$STATE/preflight_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "PREFLIGHT_OK"
    ;;
  schedule)
    schedule
    ;;
  run-all)
    idle
    alone
    registered
    [ ! -e "$OUT" ] || fail "$OUT exists; archive it first"
    [ -x "$PROBE" ] || fail "$PROBE missing; run '$0 build' first"
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable; run sudo-check first"
    nohup "$0" run-all-inner > "$STATE/run_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/run_all.pid"
    echo "RUN_ALL_STARTED pid $(cat "$STATE/run_all.pid")"
    ;;
  resume)
    idle
    alone
    registered
    [ -s "$OUT/schedule.txt" ] || fail "$OUT/schedule.txt missing; nothing to resume (use run-all)"
    if [ -s "$STATE/run_all.pid" ] && kill -0 "$(cat "$STATE/run_all.pid")" 2>/dev/null; then fail "run_all is alive"; fi
    [ -x "$PROBE" ] || fail "$PROBE missing; run '$0 build' first"
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable; run sudo-check first"
    RESUME=1 nohup "$0" run-all-inner >> "$STATE/run_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/run_all.pid"
    echo "RESUME_STARTED pid $(cat "$STATE/run_all.pid")"
    ;;
  run-all-inner)
    alone
    registered
    mkdir -p "$OUT"
    guard
    boot=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)
    if [ "${RESUME:-0}" = 1 ]; then          # the registered schedule as first written; never regenerated
      [ -s "$OUT/schedule.txt" ] || fail "$OUT/schedule.txt missing; nothing to resume"
      log "RESUME seed $SEED settle $SETTLE git $(git rev-parse HEAD) boot $boot"
      preflight "$OUT/resume_$(date -u +%Y%m%dT%H%M%SZ)"
    else
      log "START seed $SEED settle $SETTLE git $(git rev-parse HEAD) boot $boot"
      preflight "$OUT"
      schedule > "$OUT/schedule.txt"
    fi
    run_schedule "$OUT/schedule.txt" "$OUT"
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
  *) echo "usage: $0 probe | sudo-check | build | smoke | preflight | schedule | run-all | resume | status | restore" >&2
     exit 2 ;;
esac
