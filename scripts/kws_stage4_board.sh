#!/bin/sh
# KWS Stage 4 board protocol (docs/results-kws-stage4.md). Run detached from the
# board copy's root after syncing this branch's tracked files (git ls-files | tar).
# The evaluation stream WAV sits in the gitignored artifacts/kws_stage4/; the run
# refuses it unless its SHA256 matches docs/kws_stage4/streams.json. The process
# pins itself to the Cortex-A72 cluster (os.sched_setaffinity, no root) and
# verifies the mask against /proc/self/status before any call.
set -e
MODEL=artifacts/kws_logits_rk3576.rknn
PARAMS=docs/kws_stage4/frozen_parameters.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # single-threaded front end, as Stage 3
date -u +%FT%TZ; uptime
for suffix in "" _repeat; do
  .venv/bin/python scripts/stream_eval.py --mode run --stream eval --backend rknn --model "$MODEL" \
    --params "$PARAMS" --cpus 4-7 --out "results_board_kws_stage4$suffix"
done
date -u +%FT%TZ; uptime
echo STAGE4_DONE
