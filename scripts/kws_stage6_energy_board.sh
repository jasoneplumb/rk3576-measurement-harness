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
#                            while an arm is in flight: `kws_stage6_board.sh
#                            arm` has no no_pipeline guard of its own, and a
#                            stray arm from an aborted window would
#                            contaminate this one without failing any of the
#                            nine registered validity checks. Loud refusal,
#                            never silent overlap.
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
# #60's values are the defaults, so unset this script behaves exactly as #60
# registered it. #67's drift session (docs/preregistration-drift.md) reuses
# the same arm mechanism — in-flight marker, subtree teardown, bracketing —
# with its own state and run directories and 360 s arms, via S6E_STATE,
# S6E_OUT and S6E_ARM_RUN_S. Its pass strings are b<block>_w<position>, so
# a block's two same-arm windows get distinct run directories.
STATE=${S6E_STATE:-results_board_kws_stage6_energy}
OUT=${S6E_OUT:-results_board_kws_stage6_energy_runs}
# 600 s registered window + 45 s settle before the start mark + tail, so the
# arm's own capture span brackets the window even if the end mark is late.
# The drift session's 240 s window gets the same 45 s settle and 75 s tail.
ARM_RUN_S=${S6E_ARM_RUN_S:-720}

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

kill_tree() {     # $1: pid — children first: they outlive their parent shell
  for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done
  kill "$1" 2>/dev/null || true
}

no_stray_arm() {  # every arm, I0 included, starts from a quiet board
  # The in-flight marker, not a process pattern, is what makes this exact.
  # I0 spawns neither live_eval.py nor ea_capture -- it is a shell running
  # residency.py twice around a sleep -- and an orphaned sleep cannot be
  # pattern-matched safely, because the keeper ssh session is also an idle
  # sleep. The marker is written by arm-start, cleared only by the arm's own
  # normal exit or by arm-stop, so a crashed launcher leaves it in place and
  # the next arm-start refuses: loud refusal, never silent overlap.
  [ ! -e "$STATE/inflight" ] \
    || fail "arm $(cat "$STATE/inflight") is in flight; arm-stop it first"
  pgrep -f "[l]ive_eval.py" > /dev/null && fail "live_eval.py is running; arm-stop the previous arm first" || true
  pgrep -f "[e]a_capture" > /dev/null && fail "ea_capture is running; arm-stop the previous arm first" || true
}

mkdir -p "$STATE"
case "${1:-}" in
  arm-start)
    [ -n "${3:-}" ] || fail "arm-start needs <pass> <arm>"
    no_stray_arm
    d=$(dir_for "$2" "$3")
    [ ! -e "$d" ] || fail "$d exists; archive it first"
    mkdir -p "$OUT"
    echo "p$2 $3" > "$STATE/inflight"
    nohup "$0" arm-inner "$2" "$3" > "$OUT/p$2_$3.log" 2>&1 < /dev/null &
    echo $! > "$(pid_for "$2" "$3")"
    echo "p$2 $3" >> "$OUT/order.txt"
    log "ARM_START p$2 $3 pid $(cat "$(pid_for "$2" "$3")") seconds $ARM_RUN_S git $(git rev-parse HEAD)"
    echo "ARM_STARTED p$2 $3 pid $(cat "$(pid_for "$2" "$3")")"
    ;;
  arm-inner)
    # Wrapper around Stage 6's unchanged arm entry point, so the in-flight
    # marker is cleared by the arm's own exit whether it succeeded or failed.
    "$STAGE6" arm "$3" "$(dir_for "$2" "$3")" "$ARM_RUN_S" || rc=$?
    rm -f "$STATE/inflight"
    exit "${rc:-0}"
    ;;
  arm-alive)
    p=$(pid_for "$2" "$3")
    if [ -s "$p" ] && kill -0 "$(cat "$p")" 2>/dev/null; then echo ALIVE; else echo EXITED; fi
    ;;
  arm-stop)
    [ -n "${3:-}" ] || fail "arm-stop needs <pass> <arm>"
    p=$(pid_for "$2" "$3")
    # Walk the subtree: the arm's sleep, residency.py, live_eval.py and
    # ea_capture are all children of the launcher, and killing the launcher
    # alone would reparent them rather than end them.
    [ -s "$p" ] && kill_tree "$(cat "$p")" || true
    # Reparented survivors of an earlier crash, by name. An orphaned I0
    # sleep is deliberately not pattern-killed: the keeper ssh session holds
    # an idle sleep too, and ending it would restart the user audio units.
    pkill -f "live_eval.py --cpus 4-7 --mode run" 2>/dev/null || true
    pkill -f "ea_capture" 2>/dev/null || true
    sleep 3
    # The marker goes last, and only here: while it exists, arm-start
    # refuses, so a failed teardown cannot become a silent overlap.
    rm -f "$STATE/inflight"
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
    if [ -e "$STATE/inflight" ]; then
      # The launcher died without clearing its own marker, so something of
      # the arm may have been reparented. Refuse to call the window done.
      echo "ARM_DONE p$2 $3 INFLIGHT_MARKER_REMAINS; arm-stop it" >&2
      log "ARM_END p$2 $3 INFLIGHT_MARKER_REMAINS"
      exit 1
    fi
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
