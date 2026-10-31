#!/bin/sh
# Board-side driver for the Stage 6 duty-cycled energy session (issue #60,
# docs/preregistration-kws-stage6-energy.md). Stage 6 ran its twelve arms as
# one detached sequence; boundary-3 energy needs each arm bracketed by board
# marks instead, so the arms run one at a time, launched detached from here
# and marked by the bench host.
#
#   arm-start <pass> <arm>   launch one Stage 6 arm DETACHED for ARM_RUN_S via
#                            `kws_stage6_board.sh arm`, and return at once so
#                            the host can settle, mark, wait, mark. Refuses
#                            while any pipeline or capture process is still
#                            running: `kws_stage6_board.sh arm` has no
#                            no_pipeline guard of its own, and a stray arm
#                            from an aborted window would contaminate this
#                            one without failing any of the nine registered
#                            validity checks. Loud refusal, never silent
#                            overlap.
#   arm-stop <pass> <arm>    tear down a launched arm and its children, for
#                            the host driver's abort path (an arm launched
#                            into a window whose marks then failed)
#   arm-wait <pass> <arm>    block until that arm's process exits (host-side
#                            turnaround only; never called between marks)
#   arm-alive <pass> <arm>   print ALIVE/EXITED for that arm
#   schedule-write           write schedule.txt listing the windows that
#                            produced complete evidence, in run order, for
#                            scripts/kws_stage6_analyze.py
#   recompute-all            after every window: detached offline recompute of
#                            each pipeline run (Stage 6's invariance check)
#   recompute-status         progress of the detached recompute
#   boot                     kernel boot instant (`uptime -s`) and uptime
#
# This script measures nothing of its own. Marks are
# `kws_stage5_board.sh mark <label>` and mixer/daemon/guard handling is
# `kws_stage6_board.sh audio-stop|prepare|finish`, both unchanged.
set -e
PY=.venv/bin/python
STAGE6=scripts/kws_stage6_board.sh
STATE=results_board_kws_stage6_energy
OUT=results_board_kws_stage6_energy_runs
# 600 s registered window + 45 s settle before the start mark + tail, so the
# arm's own capture span brackets the window even if the end mark is late.
ARM_RUN_S=720

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
dir_for() { echo "$OUT/p$1_$2"; }
pid_for() { echo "$STATE/p$1_$2.pid"; }

complete() {      # $1: run dir, $2: arm — the evidence an arm must leave
  if [ "$2" = I0 ]; then
    [ -s "$1/residency_pre.json" ] && [ -s "$1/residency_post.json" ]
  else
    [ -s "$1/live_run.json" ]
  fi
}

no_pipeline() {   # every arm, I0 included, starts from a quiet board
  pgrep -f "[l]ive_eval.py" > /dev/null && fail "live_eval.py is running; arm-stop the previous arm first" || true
  pgrep -f "[e]a_capture" > /dev/null && fail "ea_capture is running; arm-stop the previous arm first" || true
}

mkdir -p "$STATE"
case "${1:-}" in
  arm-start)
    [ -n "${3:-}" ] || fail "arm-start needs <pass> <arm>"
    no_pipeline
    d=$(dir_for "$2" "$3")
    [ ! -e "$d" ] || fail "$d exists; archive it first"
    mkdir -p "$OUT"
    nohup "$STAGE6" arm "$3" "$d" "$ARM_RUN_S" > "$OUT/p$2_$3.log" 2>&1 < /dev/null &
    echo $! > "$(pid_for "$2" "$3")"
    echo "p$2 $3" >> "$OUT/order.txt"
    log "ARM_START p$2 $3 pid $(cat "$(pid_for "$2" "$3")") seconds $ARM_RUN_S git $(git rev-parse HEAD)"
    echo "ARM_STARTED p$2 $3 pid $(cat "$(pid_for "$2" "$3")")"
    ;;
  arm-alive)
    p=$(pid_for "$2" "$3")
    if [ -s "$p" ] && kill -0 "$(cat "$p")" 2>/dev/null; then echo ALIVE; else echo EXITED; fi
    ;;
  arm-stop)
    [ -n "${3:-}" ] || fail "arm-stop needs <pass> <arm>"
    p=$(pid_for "$2" "$3")
    [ -s "$p" ] && kill "$(cat "$p")" 2>/dev/null || true
    # The arm's children outlive their launcher shell, so they are named
    # explicitly. Only one arm ever runs at a time, so this cannot reach
    # another window's processes.
    pkill -f "live_eval.py --cpus 4-7 --mode run" 2>/dev/null || true
    pkill -f "ea_capture" 2>/dev/null || true
    sleep 3
    log "ARM_STOP p$2 $3"
    if pgrep -f "[l]ive_eval.py|[e]a_capture" > /dev/null; then
      echo "ARM_STOP p$2 $3 INCOMPLETE: processes remain" >&2
      pgrep -af "[l]ive_eval.py|[e]a_capture" >&2 || true
      exit 1
    fi
    echo "ARM_STOPPED p$2 $3"
    ;;
  arm-wait)
    p=$(pid_for "$2" "$3")
    [ -s "$p" ] || fail "no pid for p$2 $3"
    while kill -0 "$(cat "$p")" 2>/dev/null; do sleep 5; done
    d=$(dir_for "$2" "$3")
    if complete "$d" "$3"; then log "ARM_END p$2 $3 ok"; echo "ARM_DONE p$2 $3 ok"
    else log "ARM_END p$2 $3 INCOMPLETE"; echo "ARM_DONE p$2 $3 INCOMPLETE"; fi
    ;;
  schedule-write)
    [ -s "$OUT/order.txt" ] || fail "no order.txt; no arm has started"
    : > "$OUT/schedule.txt"
    while read -r ps arm; do
      pass=${ps#p}
      if complete "$(dir_for "$pass" "$arm")" "$arm"; then
        echo "$pass $arm" >> "$OUT/schedule.txt"
      else
        echo "omitting p$pass $arm: incomplete evidence" >&2
      fi
    done < "$OUT/order.txt"
    cat "$OUT/schedule.txt"
    ;;
  recompute-all)
    [ -s "$OUT/schedule.txt" ] || fail "run schedule-write first"
    nohup "$0" recompute-inner > "$STATE/recompute_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/recompute.pid"
    echo "RECOMPUTE_STARTED pid $(cat "$STATE/recompute.pid")"
    ;;
  recompute-inner)
    while read -r pass arm; do
      [ "$arm" = I0 ] && continue
      d=$(dir_for "$pass" "$arm")
      [ -s "$d/recompute.json" ] && { log "RECOMPUTE p$pass $arm already done"; continue; }
      if $PY scripts/live_eval.py --cpus 4-7 --mode recompute --run "$d" --out "$d/recompute.json" \
           > "$d.recompute.log" 2>&1; then log "RECOMPUTE p$pass $arm ok"
      else log "RECOMPUTE p$pass $arm FAILED"; fi
    done < "$OUT/schedule.txt"
    log RECOMPUTE_DONE
    ;;
  recompute-status)
    tail -n "${2:-5}" "$STATE/progress.log" 2>/dev/null || echo "no progress yet"
    if [ -s "$STATE/recompute.pid" ] && kill -0 "$(cat "$STATE/recompute.pid")" 2>/dev/null; then
      echo "recompute alive"
    else echo "recompute not running"; fi
    ;;
  boot)
    echo "boot_s $(uptime -s)"
    echo "uptime $(uptime -p)"
    echo "now_utc $(date -u +%FT%T.%3NZ)"
    ;;
  *) echo "usage: $0 arm-start <pass> <arm> | arm-stop <pass> <arm> | arm-alive <pass> <arm> | arm-wait <pass> <arm> | schedule-write | recompute-all | recompute-status | boot" >&2
     exit 2 ;;
esac
