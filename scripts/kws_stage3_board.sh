#!/bin/sh
# KWS Stage 3 board protocol (docs/results-kws-stage3.md). Run detached from the
# board copy's root. This branch's mfcc.py, pipeline_eval.py, and prepare_kws.py
# sit in the gitignored $CODE dir; benchmark.py and probe_output.py are the
# board copy's own. Each placement is a CPU affinity set at exec (taskset, no
# root), verified in-process against /proc/self/status (--expect-cpus).
set -e
CODE=${CODE:-results_board_kws_stage3_code}
MODEL=artifacts/kws_logits_rk3576.rknn
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1   # single-threaded front end: placement stays well defined
run() {  # $1 placement, $2 cpus, $3 suffix
  taskset -c "$2" env PYTHONPATH="$CODE:scripts" .venv/bin/python "$CODE/pipeline_eval.py" --mode run \
    --backend rknn --model "$MODEL" --subset artifacts/kws_stage3/subset.csv --wav-dir artifacts/kws_stage3/wav \
    --placement "$1" --expect-cpus "$2" --passes 3 --warmup 30 --out "results_board_kws_stage3_$1$3"
}
date -u +%FT%TZ; uptime
for suffix in "" _repeat; do
  run a72 4-7 "$suffix"        # Cortex-A72 cluster (lscpu)
  run a53 0-3 "$suffix"        # Cortex-A53 cluster
  run unpinned 0-7 "$suffix"   # every cpu allowed
done
date -u +%FT%TZ; uptime
echo STAGE3_DONE
