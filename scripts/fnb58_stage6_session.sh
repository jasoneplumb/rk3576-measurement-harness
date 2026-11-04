#!/bin/sh
# Bench-host driver for the Stage 6 duty-cycled energy session (issue #60,
# docs/preregistration-kws-stage6-energy.md). One window per arm, in the
# registered order, each bracketed exactly as #56 registered:
#
#   offset probe -> arm launched detached -> SETTLE_S -> start mark
#   -> WINDOW_S with NO ssh to the board -> end mark -> offset probe
#   -> wait for the arm to exit -> GAP_S before the next window
#
# The sequence is scripted because a hand-issued end mark landed 201 s late in
# #56 and stretched that window to 2001 s. Nothing here touches the meter:
# scripts/fnb58_logger.py runs separately, one continuous capture for the
# whole session, started before the first window and stopped after the last.
#
#   run <pass>:<arm> [...]   drive those windows in order
#   one <pass> <arm>         a single window
#
# Run it detached, under `caffeinate -dimsu`, with its log on the host:
#   nohup caffeinate -dimsu scripts/fnb58_stage6_session.sh run \
#     1:I0 1:B200 ... > <evidence>/session.log 2>&1 &
#
# A window that fails is logged and the session continues to the next one;
# the registered re-run policy (one re-run per window, instrument/logging
# failure only) is the operator's decision afterwards, never this script's.
#
# A window aborted after its arm was launched always tears that arm down
# (`arm-stop`) before returning. An arm left running would contaminate the
# next window's condition without failing any of the nine registered validity
# checks, which is why the board side also refuses to start an arm while one
# is still running.
BOARD=${BOARD:-radxa@192.168.1.210}
BOARD_DIR=${BOARD_DIR:-rk3576-harness}
EVID=${EVID:-results_board_kws_stage6_energy}
# Registered timings. The 600 s window sits inside the arm's 720 s run, 45 s
# after its launch, leaving a 75 s tail so a late end mark is still bracketed.
SETTLE_S=${SETTLE_S:-45}
WINDOW_S=${WINDOW_S:-600}
GAP_S=${GAP_S:-30}
STAGE6E=scripts/kws_stage6_energy_board.sh
# Extension points for #67's drift session (docs/preregistration-drift.md).
# Unset, they reproduce #60 exactly: s6e_p<pass>_<arm> tags, #60's mark, and
# the board script's own defaults. The drift session sets:
#   EVID=results_board_kws_drift WINDOW_S=240 TAG_PREFIX=drift_
#   MARK_CMD='.venv/bin/python scripts/drift_mark.py
#             --out results_board_kws_drift/marks.jsonl'
#   BOARD_ENV='S6E_ARM_RUN_S=360 S6E_STATE=results_board_kws_drift
#              S6E_OUT=results_board_kws_drift_runs'
# and runs the registered schedule, six blocks of A0, C1000, C1000, A0, with
# pass strings b<block>_w<position> — giving the registered tags
# drift_b<block>_w<position>_<arm>:
#   run $(for b in 1 2 3 4 5 6; do printf 'b%s_w1:A0 b%s_w2:C1000 \
#     b%s_w3:C1000 b%s_w4:A0 ' $b $b $b $b; done)
#
# One more extension point for #67's governor-pin session
# (docs/preregistration-governor-pin.md, #75): GOV_CMD, the board-side
# governor command. Unset, nothing below changes. Set, e.g.
#   GOV_CMD='GOV_STATE=results_board_kws_gov scripts/governor_pin_board.sh'
#   TAG_PREFIX=gov_ EVID=results_board_kws_gov ...
# then, as registered:
#   - every spec is exactly <pass>:<arm>:<condition>, condition OD or PF, and
#     any other shape is refused before SESSION_START, with no board contact;
#   - the fields are taken positionally (the two-field split below would
#     bind the arm to the condition); the arm alone reaches arm-start,
#     arm-wait and arm-stop; the tag is ${TAG_PREFIX}<pass>_<condition>;
#   - before the first window: `sudo-check`, then `save`, with `restore`
#     trapped on any exit of this script, success, abort or interrupt;
#   - step 0 of every window, OD after OD included: `set ondemand|performance`
#     with read-back, before the offset probe and the arm launch. A failed
#     set aborts the window before launch (a launch reason).
# The registered schedule, odd blocks OD PF PF OD and even blocks PF OD OD PF:
#   run $(for b in 1 2 3 4 5 6; do if [ $((b % 2)) = 1 ]; then o='OD PF PF OD';
#     else o='PF OD OD PF'; fi; p=1; for c in $o; do printf 'b%s_w%s:A0:%s ' \
#     $b $p $c; p=$((p + 1)); done; done)
#
# And one for #67's power-path session (docs/preregistration-power-path.md,
# #82): PIN_CMD, the board-side both-policy pin command. Unset, nothing below
# changes. Set, e.g.
#   PIN_CMD='PIN_STATE=results_board_kws_path scripts/cpu_pin_board.sh'
#   TAG_PREFIX=path_ EVID=results_board_kws_path
#   MARK_CMD='.venv/bin/python scripts/power_path_mark.py
#             --out results_board_kws_path/marks.jsonl' ...
# then, before SESSION_START and once only: `sudo-check`, `save` (governors
# and ondemand tunables of both policies), `set performance`, with `restore`
# trapped on any exit of this script. The pin is one condition for the whole
# session, so no window writes a governor. Specs stay <pass>:<arm>. PIN_CMD
# and GOV_CMD are refused together.
# The registered schedule, odd blocks A0 C1000 C1000 A0, even C1000 A0 A0 C1000:
#   run $(for b in 1 2 3 4 5 6; do if [ $((b % 2)) = 1 ]; then o='A0 C1000
#     C1000 A0'; else o='C1000 A0 A0 C1000'; fi; p=1; for a in $o; do
#     printf 'b%s_w%s:%s ' $b $p $a; p=$((p + 1)); done; done)
TAG_PREFIX=${TAG_PREFIX:-s6e_p}
MARK_CMD=${MARK_CMD:-scripts/kws_stage5_board.sh mark}
BOARD_ENV=${BOARD_ENV:-}
GOV_CMD=${GOV_CMD:-}
PIN_CMD=${PIN_CMD:-}

say() { echo "$(date -u +%FT%TZ) $*"; }
bssh() { ssh -o BatchMode=yes "$BOARD" "cd $BOARD_DIR && $*"; }

probe() {         # $1: tag — appends one record to the window's offsets file
  python3 scripts/host_board_clock_offset.py --host "$BOARD" \
    --out "$EVID/$1_offsets.json"
}

abort() {         # $1: reason — never leave a launched arm running
  say "WINDOW_ABORT $tag: $1"
  bssh "$BOARD_ENV $STAGE6E arm-stop $pass $arm" \
    || say "WINDOW_ABORT $tag: arm-stop FAILED; the board may still be "\
"running an arm, and the next arm-start will refuse until it is cleared"
  return 1
}

governor() {      # OD | PF -> the governor step 0 writes
  case "$1" in OD) echo ondemand ;; PF) echo performance ;; *) return 1 ;; esac
}

check_specs() {   # GOV_CMD set: every spec <pass>:<arm>:<OD|PF>, nothing else
  for spec in "$@"; do
    rest=${spec#*:}
    case "$spec" in *:*:*) ;; *) echo "bad spec '$spec': GOV_CMD needs <pass>:<arm>:<condition>" >&2; return 1 ;; esac
    case "$rest" in *:*:*) echo "bad spec '$spec': more than three fields" >&2; return 1 ;; esac
    [ -n "${spec%%:*}" ] && [ -n "${rest%%:*}" ] \
      || { echo "bad spec '$spec': empty field" >&2; return 1; }
    governor "${spec##*:}" > /dev/null \
      || { echo "bad spec '$spec': condition must be OD or PF" >&2; return 1; }
  done
}

gov_setup() {     # before the first window; restore is trapped from here on
  trap 'gov_restore' EXIT
  trap 'exit 130' INT TERM
  bssh "$GOV_CMD sudo-check" || { say "SESSION_ABORT: sudo-check failed"; exit 1; }
  bssh "$GOV_CMD save" || { say "SESSION_ABORT: save failed"; exit 1; }
}

gov_restore() {
  if bssh "$GOV_CMD restore"; then say "GOVERNOR_RESTORED"
  else say "GOVERNOR_RESTORE_FAILED: restore policy4 by hand"; fi
}

pin_setup() {     # before SESSION_START, once; restore is trapped from here on
  trap 'pin_restore' EXIT
  trap 'exit 130' INT TERM
  bssh "$PIN_CMD sudo-check" || { say "SESSION_ABORT: sudo-check failed"; exit 1; }
  bssh "$PIN_CMD save" || { say "SESSION_ABORT: save failed"; exit 1; }
  bssh "$PIN_CMD set performance" \
    || { say "SESSION_ABORT: pin set failed"; exit 1; }
}

pin_restore() {
  if bssh "$PIN_CMD restore"; then say "PIN_RESTORED"
  else say "PIN_RESTORE_FAILED: restore both policies and their tunables by hand"; fi
}

hooks() {         # the session-level hooks; GOV_CMD and PIN_CMD exclude each other
  if [ -n "$GOV_CMD" ] && [ -n "$PIN_CMD" ]; then
    echo "GOV_CMD and PIN_CMD are mutually exclusive" >&2; exit 2
  fi
}

one() {           # $1: pass, $2: arm, $3: condition (GOV_CMD set only)
  pass=$1; arm=$2; cond=${3:-}
  if [ -n "$GOV_CMD" ]; then tag="${TAG_PREFIX}${pass}_${cond}"
  else tag="${TAG_PREFIX}${pass}_${arm}"; fi
  say "WINDOW_BEGIN $tag"
  if [ -n "$GOV_CMD" ]; then
    bssh "$GOV_CMD set $(governor "$cond")" \
      || { say "WINDOW_ABORT $tag: governor set failed"; return 1; }
  fi
  probe "$tag" || { say "WINDOW_ABORT $tag: offset probe failed"; return 1; }
  bssh "$BOARD_ENV $STAGE6E arm-start $pass $arm" \
    || { say "WINDOW_ABORT $tag: arm-start failed"; return 1; }
  sleep "$SETTLE_S"
  bssh "$MARK_CMD ${tag}_start" || abort "start mark failed" || return 1
  say "MARKED ${tag}_start; $WINDOW_S s with no board ssh"
  sleep "$WINDOW_S"
  bssh "$MARK_CMD ${tag}_end" || say "WINDOW_FAIL $tag: end mark failed"
  say "MARKED ${tag}_end"
  probe "$tag" || say "WINDOW_FAIL $tag: closing offset probe failed"
  bssh "$BOARD_ENV $STAGE6E arm-wait $pass $arm" \
    || { say "WINDOW_FAIL $tag: arm-wait failed"; abort "arm did not exit"; }
  say "WINDOW_END $tag"
}

mkdir -p "$EVID"
case "${1:-}" in
  run)
    shift
    [ -n "${1:-}" ] || { echo "run needs <pass>:<arm> ..." >&2; exit 2; }
    hooks
    if [ -n "$GOV_CMD" ]; then
      check_specs "$@" || exit 2
      gov_setup
    fi
    [ -z "$PIN_CMD" ] || pin_setup
    say "SESSION_START board $BOARD windows $* settle $SETTLE_S window $WINDOW_S"
    for spec in "$@"; do
      if [ -n "$GOV_CMD" ]; then
        rest=${spec#*:}
        one "${spec%%:*}" "${rest%%:*}" "${spec##*:}" || say "WINDOW_SKIPPED $spec"
      else
        one "${spec%%:*}" "${spec##*:}" || say "WINDOW_SKIPPED $spec"
      fi
      sleep "$GAP_S"
    done
    say "SESSION_END"
    ;;
  one)
    [ -n "${3:-}" ] || { echo "one needs <pass> <arm>" >&2; exit 2; }
    hooks
    if [ -n "$GOV_CMD" ]; then
      check_specs "$2:$3:${4:-}" || exit 2
      gov_setup
    fi
    [ -z "$PIN_CMD" ] || pin_setup
    one "$2" "$3" "${4:-}"
    ;;
  *) echo "usage: $0 run <pass>:<arm>[:<condition>] [...] | one <pass> <arm> [<condition>]" >&2; exit 2 ;;
esac
