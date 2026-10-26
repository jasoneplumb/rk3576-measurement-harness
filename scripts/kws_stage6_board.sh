#!/bin/sh
# KWS Stage 6 board protocol (docs/preregistration-kws-stage6.md): duty
# cycling by burst evaluation, power-state residency counters only. Energy is
# NOT measured in Stage 6. Unattended: the orchestrator holds one keeper ssh
# session open for the whole run, so the user audio units stopped here stay
# stopped (Stage 5 finding 3: each new session's user manager restarts
# them). Mixer, loopback, ADC check, and guard are Stage 5's, unchanged.
#
#   audio-stop | audio-restore   stop / restart the user audio units
#   prepare                      registered mixer + loopback off + ADC
#                                non-zero check; mixer guard detached
#   probe-alsa                   capability probe, not data: the ALSA
#                                period/buffer negotiated per request
#   smoke                        20 s A0, B1000, C200 + recompute; not data
#   schedule                     the pre-registered arm order (seed 6)
#   run-all                      detach the full run: two passes of every
#                                arm, recompute of every pipeline run, W x2
#   status                       progress of the detached run
#   finish                       stop the guard, mixer snapshot, reasserts
#   arm <name> <dir> <seconds>   internal: one arm
#   run-all-inner | guard        internal
set -e
PY=.venv/bin/python
MODEL=artifacts/kws_logits_rk3576.rknn
STATE=results_board_kws_stage6
OUT=results_board_kws_stage6_runs
ARM_SECONDS=600
SETTLE=30
SEED=6
ARMS="I0 A0 B200 B1000 C200 C1000"
# C arms: ALSA period near the burst interval, two periods per buffer
# (fixed after the capability probe, before any measured run).
C200_PERIOD=3200
C200_BUFFER=6400
C1000_PERIOD=16000
C1000_BUFFER=32000
CARD=$(sed -n 's/^ *\([0-9]\{1,\}\) \[rockchipes8388.*/\1/p' /proc/asound/cards)
[ -n "$CARD" ] || { echo "FAIL: ES8388 card not found" >&2; exit 1; }
RESPEAKER=$(sed -n 's/^ *\([0-9]\{1,\}\) \[Array.*/\1/p' /proc/asound/cards)
GUARD_PERIOD=10
AUDIO_UNITS="pipewire.socket pipewire-pulse.socket pipewire.service pipewire-pulse.service wireplumber.service"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ALSA_CONFIG_PATH="/usr/share/alsa/alsa.conf:$(pwd)/capture/es8388_loopback.conf"
MIC_SPEC="Main Mic Switch|on
Headset Mic Switch|off
Left PGA Mux|2
Differential Mux|0
Left Channel Capture Volume|3
SAI1 SDI0 Loopback Switch|0"

fail() { echo "FAIL: $1" >&2; exit 1; }
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATE/progress.log"; }
mixer_get() { amixer -c "$CARD" cget "name=$1" | sed -n 's/^ *: values=//p'; }

mixer_apply() {
  printf '%s\n' "$MIC_SPEC" | while IFS='|' read -r name value; do
    amixer -q -c "$CARD" cset "name=$name" "$value"
    got=$(mixer_get "$name")
    [ "$got" = "$value" ] || fail "mixer '$name' is '$got', wanted '$value'"
  done
}

snapshot() {      # $1: tag
  for c in $CARD $RESPEAKER; do amixer -c "$c" contents > "$STATE/mixer_card${c}_$1.txt" 2>&1 || true; done
  { date -u +%FT%TZ; systemctl --user list-units --all --no-pager $AUDIO_UNITS 2>&1 || true
    echo '# remaining audio daemons (user pid comm)'
    ps -eo user:20,pid,comm | grep -E '[p]ipewire|[w]ireplumber' || true; } > "$STATE/audio_daemons_$1.txt"
}

loopback_disable() {  # Disable only takes effect while the SAI runs (Stage 4b)
  arecord -q -D "hw:$CARD,0" -f S16_LE -r 16000 -c 2 -d 2 /dev/null < /dev/null &
  rec=$!
  sleep 0.5
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 1
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 0
  wait "$rec"
  $PY scripts/loopback_probe.py --mode level --label adc_check --seconds 1 --require-signal \
    --capture-device "hw:$CARD,0" --mixer-cards "$CARD" --out "$STATE/adc_check.json"
}

units_stopped() {
  for u in $AUDIO_UNITS; do
    systemctl --user is-active -q "$u" && fail "unit $u active; run audio-stop first" || true
  done
}

no_pipeline() { pgrep -f "[l]ive_eval.py|[n]pu_wake.py" > /dev/null && fail "a pipeline is running" || true; }

arm() {           # $1: arm, $2: output dir, $3: seconds
  case "$1" in
    I0)
      mkdir -p "$2"
      $PY scripts/residency.py snapshot --out "$2/residency_pre.json"
      sleep "$3"
      $PY scripts/residency.py snapshot --out "$2/residency_post.json"
      $PY scripts/residency.py delta "$2/residency_pre.json" "$2/residency_post.json" --out "$2/residency_delta.json"
      return ;;
    A0) flags="--period 320 --buffer 3200" ;;
    B200) flags="--period 320 --buffer 3200 --burst-ms 200" ;;
    B1000) flags="--period 320 --buffer 3200 --burst-ms 1000" ;;
    C200) flags="--period $C200_PERIOD --buffer $C200_BUFFER" ;;
    C1000) flags="--period $C1000_PERIOD --buffer $C1000_BUFFER" ;;
    *) fail "unknown arm $1" ;;
  esac
  # shellcheck disable=SC2086
  $PY scripts/live_eval.py --cpus 4-7 --mode run --backend rknn --model "$MODEL" --source alsa \
    --device "hw:$CARD,0" --mixer-card "$CARD" --seconds "$3" --save-pcm $flags --out "$2"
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
    rm "$STATE/stopped_units.txt"
    ;;
  prepare)
    units_stopped
    no_pipeline
    mixer_apply
    snapshot before
    loopback_disable
    nohup "$0" guard > /dev/null 2>&1 &
    echo $! > "$STATE/guard.pid"
    echo "PREPARED card $CARD guard $(cat "$STATE/guard.pid")"
    ;;
  guard)
    set +e
    while :; do
      printf '%s\n' "$MIC_SPEC" | while IFS='|' read -r name value; do
        got=$(mixer_get "$name")
        if [ "$got" != "$value" ]; then
          amixer -q -c "$CARD" cset "name=$name" "$value" || echo "$(date -u +%FT%TZ) FAIL cset '$name' '$value'"
          echo "$(date -u +%FT%TZ) REASSERT '$name' was '$got' set '$value' now '$(mixer_get "$name")'"
        fi
      done >> "$STATE/mixer_guard.log"
      echo "$(date -u +%FT%TZ) checked" >> "$STATE/mixer_guard.log"
      sleep "$GUARD_PERIOD"
    done
    ;;
  probe-alsa)
    units_stopped
    no_pipeline
    mkdir -p "$STATE/alsa_probe"
    for req in "320 3200" "1600 3200" "3200 6400" "8000 16000" "16000 32000" "32000 64000"; do
      set -- $req
      meta="$STATE/alsa_probe/p$1_b$2.json"
      artifacts/ea_capture --source alsa --device "hw:$CARD,0" --seconds 3 --period "$1" --buffer "$2" \
        --meta "$meta" > /dev/null 2> "$STATE/alsa_probe/p$1_b$2.err" || echo "request $1/$2: ea_capture exited $?"
      $PY - "$meta" "$1" "$2" <<'EOF'
import json, sys
try:
    m = json.load(open(sys.argv[1]))
except (OSError, ValueError) as e:
    print(f"request period {sys.argv[2]} buffer {sys.argv[3]}: no meta ({e})")
    raise SystemExit(0)
a, c = m.get("alsa") or {}, m["counters"]
print(f"request period {sys.argv[2]} buffer {sys.argv[3]} -> period {a.get('period_size')} "
      f"buffer {a.get('buffer_size')} periods {a.get('periods')}; blocks {c['blocks_pushed']} "
      f"gap {c['adapter_gap_samples']} overruns {c['overrun_recoveries']} stop {m['stop_reason']}")
EOF
    done
    ;;
  smoke)
    units_stopped
    no_pipeline
    d="$STATE/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
    for a in A0 B1000 C200; do arm "$a" "$d/$a" 20 > "$d.$a.log" 2>&1 || { tail -5 "$d.$a.log"; fail "smoke $a"; }; done
    for a in B1000 C200; do
      $PY scripts/live_eval.py --cpus 4-7 --mode recompute --run "$d/$a" --out "$d/$a/recompute.json" \
        > "$d.$a.recompute.log" 2>&1 || { tail -5 "$d.$a.recompute.log"; fail "recompute $a"; }
    done
    echo "SMOKE_DONE $d"
    ;;
  schedule)
    schedule
    ;;
  run-all)
    units_stopped
    no_pipeline
    [ -s "$STATE/guard.pid" ] && kill -0 "$(cat "$STATE/guard.pid")" 2>/dev/null || fail "no mixer guard; run prepare"
    [ ! -e "$OUT" ] || fail "$OUT exists; archive it first"
    nohup "$0" run-all-inner > "$STATE/run_all.log" 2>&1 < /dev/null &
    echo $! > "$STATE/run_all.pid"
    echo "RUN_ALL_STARTED pid $(cat "$STATE/run_all.pid")"
    ;;
  run-all-inner)
    mkdir -p "$OUT"
    log "START seed $SEED arms '$ARMS' seconds $ARM_SECONDS settle $SETTLE git $(git rev-parse HEAD)"
    schedule > "$OUT/schedule.txt"
    while read -r pass a; do
      sleep "$SETTLE"
      log "ARM_START p$pass $a"
      if arm "$a" "$OUT/p${pass}_$a" "$ARM_SECONDS" > "$OUT/p${pass}_$a.log" 2>&1; then
        log "ARM_END p$pass $a ok"
      else
        log "ARM_END p$pass $a FAILED (see p${pass}_$a.log)"
      fi
    done < "$OUT/schedule.txt"
    for d in "$OUT"/p*_A* "$OUT"/p*_B* "$OUT"/p*_C*; do
      [ -d "$d" ] || continue
      if $PY scripts/live_eval.py --cpus 4-7 --mode recompute --run "$d" --out "$d/recompute.json" \
           > "$d.recompute.log" 2>&1; then log "RECOMPUTE $(basename "$d") ok"
      else log "RECOMPUTE $(basename "$d") FAILED"; fi
    done
    for w in w1 w2; do
      sleep "$SETTLE"
      if $PY scripts/npu_wake.py --cpus 4-7 --model "$MODEL" --out "$OUT/$w" > "$OUT/$w.log" 2>&1; then
        log "W $w ok"
      else log "W $w FAILED"; fi
    done
    log DONE
    ;;
  status)
    tail -n "${2:-5}" "$STATE/progress.log" 2>/dev/null || echo "no progress yet"
    if [ -s "$STATE/run_all.pid" ] && kill -0 "$(cat "$STATE/run_all.pid")" 2>/dev/null; then
      echo "run_all alive"
    else echo "run_all not running"; fi
    ;;
  finish)
    kill "$(cat "$STATE/guard.pid")" 2>/dev/null || true
    snapshot after
    grep REASSERT "$STATE/mixer_guard.log" || echo "mixer guard: no control changed"
    echo FINISHED
    ;;
  arm)
    arm "$2" "$3" "$4"
    ;;
  *) echo "usage: $0 audio-stop | audio-restore | prepare | probe-alsa | smoke | schedule | run-all | status | finish" >&2
     exit 2 ;;
esac
