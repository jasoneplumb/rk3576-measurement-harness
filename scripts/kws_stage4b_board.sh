#!/bin/sh
# KWS Stage 4b board protocol (docs/results-kws-stage4b.md). Run detached from
# the board copy's root after syncing this branch's tracked files and copying
# artifacts/ea_capture + its provenance (make capture-build). The evaluation
# stream WAV sits in the gitignored artifacts/kws_stage4/; live_eval refuses it
# unless its SHA256 matches docs/kws_stage4/streams.json. Every process pins
# itself to the Cortex-A72 cluster (os.sched_setaffinity, no root), verifies
# the mask, and the capture child inherits it.
#
#   all                soak (30 min, microphone, no model), ambient (30 min,
#                      microphone, full pipeline), inject (evaluation stream
#                      released in real time through the same capture path),
#                      inject repeat
#   playback           the operator's played-back reference (13 min,
#                      microphone at the registered gain, full pipeline,
#                      delivered audio kept board-side for alignment)
#   playback-acoustic  the same, at the mixer state that made the onboard
#                      microphone audible in the operator session (addendum)
#   playback-loopback  the wired digital loopback channel (addendum): SAI1
#                      playback SDO0 routed into capture SDI0, no sound; this
#                      script plays the evaluation stream 5 s after the first
#                      captured frame
#   loopback-bringup   the channel's bring-up evidence (addendum): 5 s probes
#                      of the evaluation stream (scripts/loopback_probe.py)
#                      over the SAI loopback controls and channel counts,
#                      the frozen channel at four stream positions, and the
#                      XVF3800 path (board headphone out wired to its line
#                      input, loopback off); results_board_kws_stage4b_loopback_bringup
#
# The playback cases write results_board_kws_stage4b_playback (what
# make kws-stage4b-analyze reads) and refuse to reuse it; archive a previous
# run first. Around every run (addendum, operator session 2026-10-22):
#   - the user-session audio daemons (PipeWire, WirePlumber, and their socket
#     units) are stopped and restored afterwards: WirePlumber rewrote the
#     ES8388 mixer mid-run. A greeter-owned pair (user Debian-gdm) cannot be
#     stopped without sudo, so
#   - a mixer guard re-reads the case's controls every 10 s and re-asserts any
#     that changed, logging each change (mixer_guard.log in the results dir);
#   - full mixer contents of the ES8388 (card ID rockchipes8388) and the
#     reSpeaker XVF3800 (card ID Array) are saved before and after; cards are
#     addressed by ID, never by number, because enumeration order changes per
#     boot (#81);
#   - 'SAI1 SDI0 Loopback Switch' Disable written while the SAI is idle is
#     lost: the capture input stays latched to the idle playback serializer
#     and delivers digital zero, with the control reading Disable (addendum).
#     It is therefore written while a capture runs, and every microphone run
#     (and the exit of a loopback run) first checks that the ADC delivers
#     non-zero samples.
set -e
MODEL=artifacts/kws_logits_rk3576.rknn
WAV=artifacts/kws_stage4/eval_stream.wav
PY=.venv/bin/python
OUT=results_board_kws_stage4b
CARD=rockchipes8388   # ALSA card ID, not a number: enumeration order changes per boot (#81)
GUARD_PERIOD=10
AUDIO_UNITS="pipewire.socket pipewire-pulse.socket pipewire.service pipewire-pulse.service wireplumber.service"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # single-threaded front end, as Stages 3-4
# the loopback channel's mono views over the 2-channel ES8388 PCM (capture/es8388_loopback.conf)
export ALSA_CONFIG_PATH="/usr/share/alsa/alsa.conf:$(pwd)/capture/es8388_loopback.conf"

# Mixer states: one "control|value" per line, value as `amixer cget` prints it
# (on/off, an integer, or an enumerated item's index).
# Registered capture configuration: the onboard microphone's pin (device tree
# routes LINPUT1/LINPUT2 <- "Main Mic") and the left PGA at the boot default.
# Headset Mic is off: the board boots routed to the (unplugged) headset jack.
MIC_REGISTERED="Main Mic Switch|on
Headset Mic Switch|off
Left PGA Mux|2
Differential Mux|0
Left Channel Capture Volume|3"
# Operator session, attempt 3: the onboard microphone heard a loudspeaker at
# 30 cm (max -24 dBFS) with both PGAs at step 8 and the differential mux on
# Line 1 (Line 2 is ~25 dB lower: the microphone is not on Line 2).
MIC_ACOUSTIC="Main Mic Switch|on
Headset Mic Switch|off
Left PGA Mux|2
Right PGA Mux|2
Differential Mux|0
Left Channel Capture Volume|8
Right Channel Capture Volume|8"
# Wired digital loopback (frozen by scripts/loopback_probe.py, addendum):
# SDO0 -> SDI0 on both slots, no I2S L/R split, both directions 2-channel
# (the es8388_lb_* views), SAI mono modes off.
LOOPBACK="SAI1 SDI0 Loopback Switch|1
SAI1 SDI0 Loopback Src Select|0
SAI1 SDI0 Loopback I2S LR Switch|0
SAI1 Receive Mono Switch|0
SAI1 Transmit Mono Switch|0"
LOOPBACK_OFF="SAI1 SDI0 Loopback Switch|0"
PROBE="$PY scripts/loopback_probe.py"

mixer_get() { amixer -c "$CARD" cget "name=$1" | sed -n 's/^ *: values=//p'; }

mixer_apply() {   # $1: spec; refuses a control that does not take its value
  printf '%s\n' "$1" | while IFS='|' read -r name value; do
    amixer -q -c "$CARD" cset "name=$name" "$value"
    got=$(mixer_get "$name")
    [ "$got" = "$value" ] || { echo "FAIL: mixer '$name' is '$got', wanted '$value'" >&2; exit 1; }
  done
}

mixer_guard() {   # $1: spec, $2: log; re-asserts any control that changed
  set +e          # its own (background) subshell: a failed amixer call is logged, never ends the guard
  while :; do
    printf '%s\n' "$1" | while IFS='|' read -r name value; do
      got=$(mixer_get "$name")
      if [ "$got" != "$value" ]; then
        amixer -q -c "$CARD" cset "name=$name" "$value" || echo "$(date -u +%FT%TZ) FAIL cset '$name' '$value'"
        echo "$(date -u +%FT%TZ) REASSERT '$name' was '$got' set '$value' now '$(mixer_get "$name")'"
      fi
    done >> "$2"
    echo "$(date -u +%FT%TZ) checked" >> "$2"
    sleep "$GUARD_PERIOD"
  done
}

loopback_disable() {  # $1: level-check JSON; Disable only takes effect while the SAI runs
  arecord -q -D "hw:CARD=$CARD,DEV=0" -f S16_LE -r 16000 -c 2 -d 2 /dev/null < /dev/null &
  rec=$!
  sleep 0.5
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 1
  amixer -q -c "$CARD" cset "name=SAI1 SDI0 Loopback Switch" 0
  wait "$rec"
  $PROBE --mode level --label adc_check --seconds 1 --require-signal --out "$1"
}

snapshot() {      # $1: dir, $2: tag
  for c in "$CARD" Array; do amixer -c "$c" contents > "$1/mixer_card${c}_$2.txt" 2>&1 || true; done
  { date -u +%FT%TZ; systemctl --user list-units --all --no-pager $AUDIO_UNITS 2>&1 || true
    echo '# remaining audio daemons (user pid comm)'
    ps -eo user:20,pid,comm | grep -E '[p]ipewire|[w]ireplumber' || true; } > "$1/audio_daemons_$2.txt"
}

DAEMONS= STOPPED= GUARD_PID= PLAY_PID= LIVE_PID= LOOPBACK_SET=
cleanup() {
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true
  [ -n "$PLAY_PID" ] && kill "$PLAY_PID" 2>/dev/null || true
  [ -n "$LIVE_PID" ] && kill "$LIVE_PID" 2>/dev/null || true
  [ -n "$LOOPBACK_SET" ] && loopback_disable "${DIR:-/tmp}/adc_check_exit.json" || true
  [ -n "$STOPPED" ] && systemctl --user start $STOPPED || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

begin() {         # $1: results dir, $2: mixer spec, $3: "noguard" to vary the mixer by hand
  mkdir -p "$1"
  if [ -z "$DAEMONS" ]; then       # once per invocation; restored on exit
    for u in $AUDIO_UNITS; do systemctl --user is-active -q "$u" && STOPPED="$STOPPED $u"; done
    systemctl --user stop $AUDIO_UNITS
    DAEMONS=stopped
    echo "user audio units stopped; restored on exit:${STOPPED:- none}"
  fi
  mixer_apply "$2"
  snapshot "$1" before
  [ "$3" = noguard ] && return
  mixer_guard "$2" "$1/mixer_guard.log" &
  GUARD_PID=$!
}

end() {           # $1: results dir
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true
  snapshot "$1" after
  if [ -n "$GUARD_PID" ]; then
    grep REASSERT "$1/mixer_guard.log" || echo "mixer guard: no control changed"
  fi
  GUARD_PID=
}

probe() {         # $1: label, then loopback_probe.py options (default PCMs: the raw ES8388 PCM)
  label=$1
  shift
  $PROBE --mode probe --label "$label" --out "$DIR/$label" "$@"
}

level() {         # $1: label, then loopback_probe.py options (default: the raw ES8388 PCM, mono)
  label=$1
  shift
  $PROBE --mode level --label "$label" --seconds 2 --out "$DIR/$label.json" "$@"
}

fresh() {         # a playback run never lands in an existing dir
  [ ! -e "$1" ] || { echo "FAIL: $1 exists; archive it first" >&2; exit 1; }
}

LIVE="$PY scripts/live_eval.py --cpus 4-7"
RUN="--mode run --backend rknn --model $MODEL"
date -u +%FT%TZ; uptime
case "${1:-all}" in
  all)
    begin "${OUT}_soak" "$MIC_REGISTERED
$LOOPBACK_OFF"
    loopback_disable "${OUT}_soak/adc_check.json"
    $LIVE --mode soak --source alsa --seconds 1800 --out "${OUT}_soak"
    end "${OUT}_soak"
    date -u +%FT%TZ; uptime
    begin "${OUT}_ambient" "$MIC_REGISTERED
$LOOPBACK_OFF"
    loopback_disable "${OUT}_ambient/adc_check.json"
    $LIVE $RUN --source alsa --seconds 1800 --save-pcm --out "${OUT}_ambient"
    end "${OUT}_ambient"
    date -u +%FT%TZ; uptime
    for suffix in "" _repeat; do
      $LIVE $RUN --source wav --wav "$WAV" --stream eval --out "${OUT}_inject$suffix"
      date -u +%FT%TZ; uptime
    done ;;
  playback|playback-acoustic)
    DIR="${OUT}_playback"
    fresh "$DIR"
    if [ "$1" = playback ]; then SPEC=$MIC_REGISTERED; else SPEC=$MIC_ACOUSTIC; fi
    begin "$DIR" "$SPEC
$LOOPBACK_OFF"
    loopback_disable "$DIR/adc_check.json"
    echo "channel: $1 (onboard microphone, acoustic; loudspeaker played by the operator)" > "$DIR/channel.txt"
    $LIVE $RUN --source alsa --seconds 780 --save-pcm --out "$DIR"
    end "$DIR" ;;
  playback-loopback)
    DIR="${OUT}_playback"
    fresh "$DIR"
    want=$($PY -c "import json; print(json.load(open('docs/kws_stage4/streams.json'))['streams']['eval']['wav_sha256'])")
    [ "$(sha256sum "$WAV" | cut -d' ' -f1)" = "$want" ] || { echo "FAIL: $WAV is not the evaluation stream" >&2; exit 1; }
    LOOPBACK_SET=1
    begin "$DIR" "$MIC_REGISTERED
$LOOPBACK"
    echo "channel: wired digital loopback (SAI1 SDO0 -> SDI0, one clock domain, no sound; not acoustic)" \
      > "$DIR/channel.txt"
    probe preflight --capture-device es8388_lb_capture --play-device es8388_lb_play --start 30 --mixer-cards "$CARD"
    grep -q '"faithful": true' "$DIR/preflight/probe.json" || { echo "FAIL: pre-flight probe not faithful" >&2; exit 1; }
    $LIVE $RUN --source alsa --device es8388_lb_capture --seconds 780 --save-pcm --out "$DIR" &
    LIVE_PID=$!
    n=0
    until [ -s "$DIR/frames.jsonl" ]; do
      n=$((n + 1)); [ "$n" -le 600 ] || { echo "FAIL: no captured frame in 120 s" >&2; exit 1; }
      sleep 0.2
    done
    sleep 5
    echo "playback start $(date -u +%FT%T.%NZ)" >> "$DIR/channel.txt"
    aplay -v -D es8388_lb_play "$WAV" > "$DIR/aplay.log" 2>&1 < /dev/null &
    PLAY_PID=$!
    wait "$PLAY_PID"
    PLAY_PID=
    echo "playback end $(date -u +%FT%T.%NZ)" >> "$DIR/channel.txt"
    wait "$LIVE_PID"
    LIVE_PID=
    end "$DIR" ;;
  loopback-bringup)
    DIR="${OUT}_loopback_bringup"
    fresh "$DIR"
    LOOPBACK_SET=1
    begin "$DIR" "$MIC_REGISTERED" noguard
    loopback_disable "$DIR/adc_start.json"      # the ADC delivers: the loopback is off
    mixer_apply "$LOOPBACK"                     # written idle: takes effect
    level idle_enabled                          # digital zero: the idle playback serializer
    C2="--channels 2" P2="--play-channels 2"
    probe hw_c1_p1
    probe hw_c2_p2 $C2 $P2
    probe hw_c1_p2 $P2
    probe hw_c2_p1 $C2
    mixer_apply "SAI1 Receive Mono Switch|1"
    probe rxmono_c1_p2 $P2
    mixer_apply "SAI1 Transmit Mono Switch|1"
    probe bothmono_c1_p1
    mixer_apply "SAI1 Receive Mono Switch|0"
    probe txmono_c2_p1 $C2
    mixer_apply "$LOOPBACK"
    mixer_apply "SAI1 SDI0 Loopback Src Select|1"
    probe src_sdo1_c2_p2 $C2 $P2
    mixer_apply "$LOOPBACK"
    mixer_apply "SAI1 SDI0 Loopback I2S LR Switch|1"
    probe lrsplit_c2_p2 $C2 $P2
    mixer_apply "$LOOPBACK"
    for start in 30 200 450 640; do
      probe "frozen_$start" --capture-device es8388_lb_capture --play-device es8388_lb_play --start "$start"
    done
    mixer_apply "$LOOPBACK_OFF"                 # written idle: lost
    level idle_disable_written
    probe off_idle_c2_p2 $C2 $P2
    loopback_disable "$DIR/adc_after_active_disable.json"
    probe off_active_c2_p2 $C2 $P2
    XVF="--capture-device hw:CARD=Array,DEV=0 --channels 2 --play-device es8388_lb_play"
    probe xvf_speech_30 $XVF --start 30
    probe xvf_speech_450 $XVF --start 450
    probe xvf_pink_92 $XVF --start 92.3 --seconds 2
    probe xvf_white_85 $XVF --start 85.35 --seconds 1.35
    end "$DIR"
    for f in "$DIR"/*.json; do
      $PY -c "import json, sys; r = json.load(open(sys.argv[1])); print(r['label'], r['channels'])" "$f"
    done
    for f in "$DIR"/*/probe.json; do
      $PY -c "import json, sys; r = json.load(open(sys.argv[1])); print(r['label'], round(r['play_wall_s'], 2),
          [(c['channel'], c['faithful'], c['envelope_time_scale'] and c['envelope_time_scale']['scale'],
            c['window_correlation']['min'], c['exactness'] and c['exactness']['identical_fraction'])
           for c in r['channels']])" "$f"
    done ;;
  *) echo "usage: $0 [all|playback|playback-acoustic|playback-loopback|loopback-bringup]" >&2; exit 2 ;;
esac
date -u +%FT%TZ; uptime
echo STAGE4B_DONE
