#!/bin/sh
# KWS Stage 4b board protocol (docs/results-kws-stage4b.md). Run detached from
# the board copy's root after syncing this branch's tracked files and copying
# artifacts/ea_capture + its provenance (make capture-build). The evaluation
# stream WAV sits in the gitignored artifacts/kws_stage4/; live_eval refuses it
# unless its SHA256 matches docs/kws_stage4/streams.json. Every process pins
# itself to the Cortex-A72 cluster (os.sched_setaffinity, no root), verifies
# the mask, and the capture child inherits it.
#
#   all       soak (30 min, microphone, no model), ambient (30 min, microphone,
#             full pipeline), inject (evaluation stream released in real time
#             through the same capture path), inject repeat
#   playback  the operator's played-back reference (13 min, microphone, full
#             pipeline, delivered audio kept board-side for alignment)
set -e
MODEL=artifacts/kws_logits_rk3576.rknn
WAV=artifacts/kws_stage4/eval_stream.wav
PY=.venv/bin/python
OUT=results_board_kws_stage4b
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # single-threaded front end, as Stages 3-4
# capture configuration: the onboard microphone's pin (device tree routes
# LINPUT1/LINPUT2 <- "Main Mic") and the left PGA at the board's boot default
amixer -q -c 1 sset 'Main Mic' on
amixer -q -c 1 sset 'Left Channel' 3
LIVE="$PY scripts/live_eval.py --cpus 4-7"
RUN="--mode run --backend rknn --model $MODEL"
date -u +%FT%TZ; uptime
case "${1:-all}" in
  all)
    $LIVE --mode soak --source alsa --seconds 1800 --out "${OUT}_soak"
    date -u +%FT%TZ; uptime
    $LIVE $RUN --source alsa --seconds 1800 --save-pcm --out "${OUT}_ambient"
    date -u +%FT%TZ; uptime
    for suffix in "" _repeat; do
      $LIVE $RUN --source wav --wav "$WAV" --stream eval --out "${OUT}_inject$suffix"
      date -u +%FT%TZ; uptime
    done ;;
  playback)
    $LIVE $RUN --source alsa --seconds 780 --save-pcm --out "${OUT}_playback" ;;
  *) echo "usage: $0 [all|playback]" >&2; exit 2 ;;
esac
date -u +%FT%TZ; uptime
echo STAGE4B_DONE
