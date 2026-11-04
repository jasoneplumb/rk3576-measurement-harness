#!/bin/sh
# Issue #67 power-path session, board side (docs/preregistration-power-path.md,
# #82): pins BOTH cpufreq policies — policy0 (A53, CPUs 0-3) and policy4
# (A72, CPUs 4-7) — for the whole session, and restores each policy's
# governor AND its ondemand tunables afterwards. #77's governor_pin_board.sh
# (policy4, name only) is left unchanged so #78 stays reproducible; this script
# closes the gap #78 disclosed (deviations 1-2): writing scaling_governor
# re-initializes the governor's tunables, so restoring the name alone leaves
# kernel defaults behind.
#
# All writes go through `sudo -n tee`, as #41 and #77.
#
#   sudo-check          non-interactive sudo for these writes (a no-op write of
#                       each policy's current governor, read back)
#   save                once, before the first change: each policy's governor
#                       and every file in its ondemand/ tunables directory;
#                       refuses if a saved original exists
#   set <governor>      performance | ondemand on both policies: write, read
#                       back, one JSON line per policy {utc, monotonic_s,
#                       policy, requested, read_back} in the pin log; nonzero
#                       on any mismatch; refused before `save`
#   restore             each policy: saved governor, then each saved tunable,
#                       all read back and logged; on success the saved
#                       originals are archived; on any mismatch they are kept
#                       and the exit status is nonzero
#   journal <from> <to> the sshd journal between two times (after SESSION_END)
#
# Overridable for tests: PIN_STATE, CPUFREQ, PY.
set -e
STATE=${PIN_STATE:-results_board_kws_path}
CPUFREQ=${CPUFREQ:-/sys/devices/system/cpu/cpufreq}
PY=${PY:-.venv/bin/python}
POLICIES="policy0 policy4"
ORIG="$STATE/orig"
PINLOG="$STATE/pin.jsonl"

fail() { echo "FAIL: $1" >&2; exit 1; }
rd() { tr -d '[:space:]' < "$1"; }
wr() { echo "$1" | sudo -n tee "$2" > /dev/null || true; }

log() {   # $1 policy, $2 requested, $3 read_back
  $PY - "$PINLOG" "$1" "$2" "$3" <<'EOF'
import datetime, json, sys, time
mono = time.monotonic_ns() / 1e9
utc = datetime.datetime.now(datetime.timezone.utc)
with open(sys.argv[1], "a") as f:
    f.write(json.dumps({"utc": utc.strftime("%Y-%m-%dT%H:%M:%S.")
                        + f"{utc.microsecond // 1000:03d}Z",
                        "monotonic_s": mono, "policy": sys.argv[2],
                        "requested": sys.argv[3], "read_back": sys.argv[4]})
            + "\n")
EOF
}

mkdir -p "$STATE"
case "${1:-}" in
  sudo-check)
    sudo -n true 2>/dev/null || fail "non-interactive sudo unavailable"
    for p in $POLICIES; do
      g="$CPUFREQ/$p/scaling_governor"; was=$(rd "$g")
      echo "$was" | sudo -n tee "$g" > /dev/null || fail "cannot write $g"
      [ "$(rd "$g")" = "$was" ] || fail "no-op write changed $p"
    done
    echo "SUDO_OK $(for p in $POLICIES; do printf '%s=%s ' $p "$(rd "$CPUFREQ/$p/scaling_governor")"; done)"
    ;;
  save)
    [ ! -e "$ORIG" ] || fail "$ORIG exists; restore first"
    for p in $POLICIES; do
      mkdir -p "$ORIG/$p/tunables"
      rd "$CPUFREQ/$p/scaling_governor" > "$ORIG/$p/governor"
      if [ -d "$CPUFREQ/$p/ondemand" ]; then
        for t in "$CPUFREQ/$p/ondemand"/*; do
          [ -f "$t" ] && rd "$t" > "$ORIG/$p/tunables/$(basename "$t")"
        done
      fi
    done
    echo "SAVED $(for p in $POLICIES; do printf '%s=%s(%s tunables) ' $p "$(cat "$ORIG/$p/governor")" "$(ls "$ORIG/$p/tunables" | wc -l | tr -d ' ')"; done)"
    ;;
  set)
    case "${2:-}" in ondemand|performance) ;; *) fail "set ondemand|performance" ;; esac
    [ -d "$ORIG" ] || fail "no saved original; run save first"
    bad=0
    for p in $POLICIES; do
      g="$CPUFREQ/$p/scaling_governor"; wr "$2" "$g"; got=$(rd "$g")
      log "$p" "$2" "$got"
      [ "$got" = "$2" ] || { echo "FAIL: $p wrote $2, read back $got" >&2; bad=1; }
    done
    [ "$bad" = 0 ] || exit 1
    echo "SET $POLICIES $2"
    ;;
  restore)
    [ -d "$ORIG" ] || { echo "nothing saved; nothing to restore"; exit 0; }
    bad=0
    for p in $POLICIES; do
      want=$(cat "$ORIG/$p/governor"); g="$CPUFREQ/$p/scaling_governor"
      wr "$want" "$g"; got=$(rd "$g"); log "$p" "$want" "$got"
      [ "$got" = "$want" ] || { echo "FAIL: $p governor $got, wanted $want" >&2; bad=1; }
      for t in "$ORIG/$p/tunables"/*; do
        [ -f "$t" ] || continue
        f="$CPUFREQ/$p/ondemand/$(basename "$t")"; v=$(cat "$t")
        wr "$v" "$f"; got=$(rd "$f" 2>/dev/null || echo MISSING)
        log "$p:$(basename "$t")" "$v" "$got"
        [ "$got" = "$v" ] || { echo "FAIL: $f read $got, wanted $v" >&2; bad=1; }
      done
    done
    [ "$bad" = 0 ] || exit 1
    mv "$ORIG" "$ORIG.restored.$(date -u +%Y%m%dT%H%M%SZ)"
    echo "RESTORED $(for p in $POLICIES; do printf '%s=%s ' $p "$(rd "$CPUFREQ/$p/scaling_governor")"; done)"
    ;;
  journal)
    [ -n "${3:-}" ] || fail "journal <from> <to>"
    sudo -n journalctl -u ssh --since "$2" --until "$3" -o short-iso-precise --no-pager
    ;;
  *) echo "usage: $0 sudo-check | save | set <governor> | restore | journal <from> <to>" >&2
     exit 2 ;;
esac
