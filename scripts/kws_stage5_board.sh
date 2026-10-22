#!/bin/sh
# KWS Stage 5 board helpers (docs/preregistration-kws-stage5.md). The energy
# windows are bracketed by operator reads of the inline DROK meter, so the
# orchestrator runs off-board and calls short-lived subcommands here around
# each read; the long-lived pieces (mixer guard, live pipeline) are detached
# with pid files. Mixer state, daemon handling, ADC check, and snapshots are
# the Stage 4b protocol's (scripts/kws_stage4b_board.sh), unchanged.
#
#   mark <label>   append {label, utc, monotonic_s, cpufreq, devfreq} to
#                  results_board_kws_stage5/marks.jsonl and print it; the
#                  energy windows are defined by these marks
#   check-idle e1  verify E1 state (user audio units active, no pipeline)
#   check-idle e3  verify E3 state (user audio units stopped, no pipeline)
#                  and snapshot mixers + remaining daemons
#   audio-stop     stop the user audio units, recording which were active
#   audio-restore  restart exactly the units audio-stop stopped
#   e2-start       registered mixer + snapshots + ADC non-zero check, then
#                  the Stage 4b-equivalent live pipeline detached. 2100 s:
#                  the 1800 s energy window is marked only after the first
#                  captured frame, so the pipeline must outlive it; the
#                  overhang is provenance, not measurement
#   e2-status      pipeline liveness and captured-frame count (also run at
#                  the end mark: proves the window was fully covered)
#   e2-end         wait for the pipeline to exit, stop the guard, snapshot
#                  after, report guard reasserts
set -e
PY=.venv/bin/python
MODEL=artifacts/kws_logits_rk3576.rknn
STATE=results_board_kws_stage5
E2OUT=results_board_kws_stage5_e2
E2_SECONDS=2100
# Card numbers are enumeration-order and differ per boot (the reSpeaker USB
# array can grab card 0), so resolve them by name.
CARD=$(sed -n 's/^ *\([0-9]\{1,\}\) \[rockchipes8388.*/\1/p' /proc/asound/cards)
[ -n "$CARD" ] || { echo "FAIL: ES8388 card not found" >&2; exit 1; }
RESPEAKER=$(sed -n 's/^ *\([0-9]\{1,\}\) \[Array.*/\1/p' /proc/asound/cards)
GUARD_PERIOD=10
AUDIO_UNITS="pipewire.socket pipewire-pulse.socket pipewire.service pipewire-pulse.service wireplumber.service"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # single-threaded front end, as Stages 3-4b
export ALSA_CONFIG_PATH="/usr/share/alsa/alsa.conf:$(pwd)/capture/es8388_loopback.conf"

# Registered capture configuration (Stage 4b), plus loopback off. A Disable
# written while the SAI is idle is lost, so e2-start also runs the active
# loopback_disable + ADC check.
MIC_REGISTERED="Main Mic Switch|on
Headset Mic Switch|off
Left PGA Mux|2
Differential Mux|0
Left Channel Capture Volume|3"
LOOPBACK_OFF="SAI1 SDI0 Loopback Switch|0"
E2_SPEC="$MIC_REGISTERED
$LOOPBACK_OFF"

fail() { echo "FAIL: $1" >&2; exit 1; }

mixer_get() { amixer -c "$CARD" cget "name=$1" | sed -n 's/^ *: values=//p'; }

mixer_apply() {   # $1: spec; refuses a control that does not take its value
  printf '%s\n' "$1" | while IFS='|' read -r name value; do
    amixer -q -c "$CARD" cset "name=$name" "$value"
    got=$(mixer_get "$name")
    [ "$got" = "$value" ] || fail "mixer '$name' is '$got', wanted '$value'"
  done
}

snapshot() {      # $1: dir, $2: tag
  for c in $CARD $RESPEAKER; do amixer -c "$c" contents > "$1/mixer_card${c}_$2.txt" 2>&1 || true; done
  { date -u +%FT%TZ; systemctl --user list-units --all --no-pager $AUDIO_UNITS 2>&1 || true
    echo '# remaining audio daemons (user pid comm)'
    ps -eo user:20,pid,comm | grep -E '[p]ipewire|[w]ireplumber' || true; } > "$1/audio_daemons_$2.txt"
}

loopback_disable() {  # $1: level-check JSON; Disable only takes effect while the SAI runs
  arecord -q -D "hw:$CARD,0" -f S16_LE -r 16000 -c 2 -d 2 /dev/null < /dev/null &
  rec=$!
  sleep 0.5
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 1
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 0
  wait "$rec"
  $PY scripts/loopback_probe.py --mode level --label adc_check --seconds 1 --require-signal \
    --capture-device "hw:$CARD,0" --mixer-cards "$CARD" --out "$1"
}

no_pipeline() { pgrep -f "[l]ive_eval.py" > /dev/null && fail "live_eval.py is running" || true; }

mkdir -p "$STATE"
case "${1:-}" in
  mark)
    [ -n "${2:-}" ] || fail "mark needs a label"
    $PY - "$2" "$STATE/marks.jsonl" <<'EOF'
import glob, json, sys, time
rec = {"label": sys.argv[1],
       "utc": "%s.%03dZ" % (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
                            int(time.time() * 1000) % 1000),
       "monotonic_s": time.clock_gettime(time.CLOCK_MONOTONIC)}
freq = {}
for pol in sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*")):
    name = pol.rsplit("/", 1)[1]
    try:
        freq[name] = {k: open(f"{pol}/{v}").read().strip()
                      for k, v in (("cur_khz", "scaling_cur_freq"),
                                   ("governor", "scaling_governor"),
                                   ("cpus", "affected_cpus"))}
    except OSError as e:
        freq[name] = {"error": str(e)}
rec["cpufreq"] = freq
dev = {}
for cur in sorted(glob.glob("/sys/class/devfreq/*/cur_freq")):
    name = cur.split("/")[-2]
    try:
        dev[name] = open(cur).read().strip()
    except OSError as e:
        dev[name] = "error: %s" % e
rec["devfreq_hz"] = dev
line = json.dumps(rec)
with open(sys.argv[2], "a") as f:
    f.write(line + "\n")
print(line)
EOF
    ;;
  check-idle)
    case "${2:-}" in
      e1) for u in $AUDIO_UNITS; do
            systemctl --user is-active -q "$u" || fail "unit $u not active (E1 wants boot default)"
          done ;;
      e3) for u in $AUDIO_UNITS; do
            systemctl --user is-active -q "$u" && fail "unit $u active (E3 wants them stopped)" || true
          done ;;
      *) fail "check-idle needs e1 or e3" ;;
    esac
    no_pipeline
    snapshot "$STATE" "idle_$2"
    echo "IDLE_OK $2"
    ;;
  audio-stop)
    [ ! -s "$STATE/stopped_units.txt" ] || fail "stopped_units.txt already records units; run audio-restore first"
    : > "$STATE/stopped_units.txt"
    for u in $AUDIO_UNITS; do
      systemctl --user is-active -q "$u" && echo "$u" >> "$STATE/stopped_units.txt" || true
    done
    systemctl --user stop $AUDIO_UNITS
    echo "stopped; previously active: $(tr '\n' ' ' < "$STATE/stopped_units.txt")"
    ;;
  audio-restore)
    [ -s "$STATE/stopped_units.txt" ] || fail "no recorded units to restore"
    # shellcheck disable=SC2046
    systemctl --user start $(tr '\n' ' ' < "$STATE/stopped_units.txt")
    systemctl --user is-active $(tr '\n' ' ' < "$STATE/stopped_units.txt")
    ;;
  e2-start)
    [ ! -e "$E2OUT" ] || fail "$E2OUT exists; archive it first"
    for u in $AUDIO_UNITS; do
      systemctl --user is-active -q "$u" && fail "unit $u active; run audio-stop first" || true
    done
    no_pipeline
    mkdir -p "$E2OUT"
    mixer_apply "$E2_SPEC"
    snapshot "$E2OUT" before
    loopback_disable "$E2OUT/adc_check.json"
    nohup "$0" guard > /dev/null 2>&1 &
    echo $! > "$STATE/guard.pid"
    nohup $PY scripts/live_eval.py --cpus 4-7 --mode run --backend rknn --model "$MODEL" \
      --source alsa --device "hw:$CARD,0" --mixer-card "$CARD" --seconds $E2_SECONDS --save-pcm --out "$E2OUT" \
      > "$STATE/live_eval_e2.log" 2>&1 < /dev/null &
    echo $! > "$STATE/live_eval_e2.pid"
    n=0
    until [ -s "$E2OUT/frames.jsonl" ]; do
      n=$((n + 1)); [ "$n" -le 600 ] || fail "no captured frame in 120 s"
      kill -0 "$(cat "$STATE/live_eval_e2.pid")" 2>/dev/null || { tail -20 "$STATE/live_eval_e2.log" >&2; fail "pipeline exited"; }
      sleep 0.2
    done
    echo "E2_READY pid $(cat "$STATE/live_eval_e2.pid") seconds $E2_SECONDS"
    ;;
  guard)          # internal: detached by e2-start; re-asserts any changed control
    set +e
    while :; do
      printf '%s\n' "$E2_SPEC" | while IFS='|' read -r name value; do
        got=$(mixer_get "$name")
        if [ "$got" != "$value" ]; then
          amixer -q -c "$CARD" cset "name=$name" "$value" || echo "$(date -u +%FT%TZ) FAIL cset '$name' '$value'"
          echo "$(date -u +%FT%TZ) REASSERT '$name' was '$got' set '$value' now '$(mixer_get "$name")'"
        fi
      done >> "$E2OUT/mixer_guard.log"
      echo "$(date -u +%FT%TZ) checked" >> "$E2OUT/mixer_guard.log"
      sleep "$GUARD_PERIOD"
    done
    ;;
  e2-status)
    pid=$(cat "$STATE/live_eval_e2.pid" 2>/dev/null) || fail "no pipeline pid"
    if kill -0 "$pid" 2>/dev/null; then alive=yes; else alive=no; fi
    echo "pipeline_alive $alive frames $(wc -l < "$E2OUT/frames.jsonl" 2>/dev/null || echo 0)"
    [ "$alive" = yes ]
    ;;
  e2-end)
    pid=$(cat "$STATE/live_eval_e2.pid") || fail "no pipeline pid"
    while kill -0 "$pid" 2>/dev/null; do sleep 5; done
    kill "$(cat "$STATE/guard.pid")" 2>/dev/null || true
    snapshot "$E2OUT" after
    grep REASSERT "$E2OUT/mixer_guard.log" || echo "mixer guard: no control changed"
    tail -5 "$STATE/live_eval_e2.log"
    echo E2_DONE
    ;;
  *) echo "usage: $0 mark <label> | check-idle <e1|e3> | audio-stop | audio-restore | e2-start | e2-status | e2-end" >&2
     exit 2 ;;
esac
