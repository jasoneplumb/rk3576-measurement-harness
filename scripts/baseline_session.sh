#!/bin/sh
# Bench-host driver for the consolidated ROCK 4D baseline (issue #107). Reads
# the committed configuration (configs/baseline-rock4d.json) and drives the
# board through scripts/baseline_board.sh. One window per scheduled arm:
#
#   offset probe -> arm launched detached -> arm_seconds with NO ssh to the
#   board -> arm-wait -> offset probe -> gap_s before the next window
#
# The arm records its own boundaries, so no ssh mark exists and nothing logs
# in to the board while an arm runs. Nothing here touches the meter:
# scripts/fnb58_logger.py runs separately, one continuous capture started
# before `run` and stopped after it.
#
#   run            preflight, every scheduled window, then golden, vendor,
#                  versions, and the evidence pull
#   windows        preflight and the scheduled windows only
#   post           golden, vendor, versions (outside every power window)
#   pull           copy the board's results into $EVID/board
#
# Run it detached under `caffeinate -dimsu`, from a clean checkout at the run
# commit, with its log on the host:
#   nohup caffeinate -dimsu scripts/baseline_session.sh run > $EVID/session.log 2>&1 &
#
# A window that fails is logged and the session continues; re-running a window
# is the operator's decision under the registered policy, never this script's.
# An aborted window always tears its arm down, and the board refuses to start
# an arm while one is in flight.
set -u
CONFIG=${BASELINE_CONFIG:-configs/baseline-rock4d.json}
[ -f "$CONFIG" ] || { echo "run from the harness checkout: $CONFIG missing" >&2; exit 2; }
cfg() { PYTHONPATH=scripts python3 scripts/baseline_analyze.py cfg "$1" --config "$CONFIG"; }
BOARD=${BOARD:-$(cfg board.ssh)}
BOARD_DIR=${BOARD_DIR:-$(cfg board.dir)}
BOARD_OUT=${BASELINE_OUT:-$(cfg board.results)}
EVID=${EVID:-results_board_baseline}
# The same configuration at the board's path; differs from $CONFIG only for a
# smoke configuration kept outside both checkouts.
BOARD_CONFIG=${BOARD_CONFIG:-$CONFIG}
BOARD_SH="BASELINE_CONFIG=$BOARD_CONFIG BASELINE_OUT=$BOARD_OUT scripts/baseline_board.sh"
ARM_S=$(cfg arm_seconds)
GAP_S=$(cfg window.gap_s)
LAUNCH_S=${LAUNCH_S:-25}      # model load, corpus read and warm-up before the loop starts

say() { echo "$(date -u +%FT%TZ) $*"; }
bssh() { ssh -o BatchMode=yes "$BOARD" "cd $BOARD_DIR && $*"; }
probe() { python3 scripts/host_board_clock_offset.py --host "$BOARD" --out "$EVID/$1_offsets.json"; }

one() {           # $1: pass, $2: arm
  tag="p$1_$2"
  say "WINDOW_BEGIN $tag"
  probe "$tag" || { say "WINDOW_ABORT $tag: offset probe failed"; return 1; }
  bssh "$BOARD_SH arm-start $1 $2" || { say "WINDOW_ABORT $tag: arm-start failed"; return 1; }
  say "ARM_LAUNCHED $tag; $((ARM_S + LAUNCH_S)) s with no board ssh"
  sleep $((ARM_S + LAUNCH_S))
  if ! bssh "$BOARD_SH arm-wait $1 $2"; then
    say "WINDOW_FAIL $tag: arm-wait failed"
    bssh "$BOARD_SH arm-stop $1 $2" || say "WINDOW_FAIL $tag: arm-stop FAILED; clear the board by hand"
    return 1
  fi
  probe "$tag" || say "WINDOW_FAIL $tag: closing offset probe failed"
  say "WINDOW_END $tag"
}

windows() {
  bssh "$BOARD_SH preflight" || { say "SESSION_ABORT: preflight failed"; exit 1; }
  bssh "$BOARD_SH boot" | while read -r l; do say "BOARD $l"; done
  schedule=$(PYTHONPATH=scripts python3 scripts/baseline_analyze.py schedule --config "$CONFIG") \
    || { say "SESSION_ABORT: bad schedule"; exit 1; }
  say "SESSION_START board $BOARD config $CONFIG host_commit $(git rev-parse HEAD) host_dirty $(git status --porcelain | wc -l | tr -d ' ') windows $schedule arm_s $ARM_S"
  for spec in $schedule; do
    one "${spec%%:*}" "${spec##*:}" || say "WINDOW_SKIPPED $spec"
    sleep "$GAP_S"
  done
  say "WINDOWS_END"
}

post() {
  bssh "$BOARD_SH golden" | while read -r l; do say "$l"; done
  bssh "$BOARD_SH vendor" | while read -r l; do say "$l"; done
  bssh "$BOARD_SH versions" > /dev/null || say "VERSIONS_FAILED"
  bssh "$BOARD_SH boot" | while read -r l; do say "BOARD $l"; done
  say "POST_END"
}

pull() {
  mkdir -p "$EVID/board"
  if ssh -o BatchMode=yes "$BOARD" "cd $BOARD_DIR/$BOARD_OUT && tar cf - --exclude='rt_output*' ." \
       | tar xf - -C "$EVID/board"; then say "PULLED $EVID/board"
  else say "PULL_FAILED"; fi
}

mkdir -p "$EVID"
case "${1:-}" in
  run) windows; post; pull; say "SESSION_END" ;;
  windows) windows ;;
  post) post ;;
  pull) pull ;;
  *) echo "usage: $0 run | windows | post | pull" >&2; exit 2 ;;
esac
