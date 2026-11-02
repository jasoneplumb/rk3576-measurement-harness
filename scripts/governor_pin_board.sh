#!/bin/sh
# Issue #67 governor-pin session, board side (docs/preregistration-governor-pin.md,
# #75): the one manipulation the protocol makes, the A72 cpufreq policy's
# governor (policy4, CPUs 4-7), written through `sudo -n tee` as #41 did
# (scripts/resnet50_ddr_board.sh). policy0, the DDR, NPU and GPU are never
# touched.
#
#   sudo-check          verify non-interactive sudo for exactly this write (a
#                       no-op write of the current value, read back)
#   save                record the original governor once, before the first
#                       change; refuses if a saved original already exists, so a
#                       crash can never leave a pinned value recorded as "original"
#   set <governor>      ondemand | performance: write, read back, append one JSON
#                       line {utc, monotonic_s, requested, read_back} to the
#                       governor log; nonzero unless read_back == requested.
#                       Refuses before `save`, so every change is restorable
#   restore             write the saved original back, read it back, log it like
#                       `set`, then archive the saved file; nonzero on mismatch
#   journal <from> <to> the sshd journal between two times (after SESSION_END
#                       only; sudo for the read)
#
# The governor log's monotonic_s is the board's CLOCK_MONOTONIC via Python's
# time.monotonic_ns(), the clock the arm's live_run.json bracket uses, so the
# analyzer can locate each window's step-0 write before its arm launched.
#
# Overridable for tests: GOV_STATE, POLICY, PY.
set -e
STATE=${GOV_STATE:-results_board_kws_gov}
POLICY=${POLICY:-/sys/devices/system/cpu/cpufreq/policy4}
PY=${PY:-.venv/bin/python}
ORIG="$STATE/orig_policy4_governor"
GOVLOG="$STATE/governor.jsonl"

fail() { echo "FAIL: $1" >&2; exit 1; }
current() { tr -d '[:space:]' < "$POLICY/scaling_governor"; }

write_logged() {  # $1: governor. Write, read back, log; nonzero on mismatch.
  echo "$1" | sudo -n tee "$POLICY/scaling_governor" > /dev/null || true
  got=$(current)
  $PY - "$GOVLOG" "$1" "$got" <<'EOF'
import datetime, json, sys, time
mono = time.monotonic_ns() / 1e9
utc = datetime.datetime.now(datetime.timezone.utc)
with open(sys.argv[1], "a") as f:
    f.write(json.dumps({"utc": utc.strftime("%Y-%m-%dT%H:%M:%S.")
                        + f"{utc.microsecond // 1000:03d}Z",
                        "monotonic_s": mono, "requested": sys.argv[2],
                        "read_back": sys.argv[3]}) + "\n")
EOF
  [ "$got" = "$1" ] || { echo "FAIL: wrote $1, read back $got" >&2; return 1; }
}

mkdir -p "$STATE"
case "${1:-}" in
  sudo-check)
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable"
    was=$(current)
    echo "$was" | sudo -n tee "$POLICY/scaling_governor" > /dev/null \
      || fail "cannot write $POLICY/scaling_governor"
    [ "$(current)" = "$was" ] || fail "no-op write changed the governor"
    echo "SUDO_OK policy4 $was"
    ;;
  save)
    [ ! -e "$ORIG" ] || fail "$ORIG exists ($(cat "$ORIG")); restore first"
    current > "$ORIG"
    echo "SAVED policy4 $(cat "$ORIG")"
    ;;
  set)
    case "${2:-}" in ondemand|performance) ;; *) fail "set ondemand|performance" ;; esac
    [ -s "$ORIG" ] || fail "no saved original; run save first"
    write_logged "$2"
    echo "SET policy4 $2"
    ;;
  restore)
    [ -s "$ORIG" ] || { echo "nothing saved; nothing to restore"; exit 0; }
    write_logged "$(cat "$ORIG")"
    mv "$ORIG" "$ORIG.restored.$(date -u +%Y%m%dT%H%M%SZ)"
    echo "RESTORED policy4 $(current)"
    ;;
  journal)
    [ -n "${3:-}" ] || fail "journal <from> <to>"
    sudo -n journalctl -u ssh --since "$2" --until "$3" \
      -o short-iso-precise --no-pager
    ;;
  *) echo "usage: $0 sudo-check | save | set <governor> | restore | journal <from> <to>" >&2
     exit 2 ;;
esac
