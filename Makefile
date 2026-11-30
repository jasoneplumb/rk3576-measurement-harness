# RK3576 measurement harness — host-phase targets.
# All Python runs inside the pinned Ubuntu 22.04 x86-64 container for reproducibility.

IMAGE        := rkbase:latest
IMAGE_RKNN   := rkbase-convert:latest
IMAGE_KWS    := rkbase-kws:latest
PLATFORM     := linux/amd64
# rknn_model_zoo examples/resnet sources (SHA256-pinned in scripts/prepare_resnet50.py)
RN50_ONNX_URL  := https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/ResNet/resnet50-v2-7.onnx
RN50_IMAGE_URL := https://raw.githubusercontent.com/airockchip/rknn_model_zoo/837db8e992815ff8647eadb709f07067f4bc3a71/examples/resnet/model/dog_224x224.jpg
# rknn_model_zoo examples/mobilenet sources (SHA256-pinned in scripts/prepare_mobilenetv2.py)
MNV2_ONNX_URL  := https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/MobileNet/mobilenetv2-12.onnx
MNV2_ZOO       := https://raw.githubusercontent.com/airockchip/rknn_model_zoo/837db8e992815ff8647eadb709f07067f4bc3a71/examples/mobilenet/model
# ImageNetV2 matched-frequency (HF vaishaal/ImageNetV2, MIT, not gated), revision + archive SHA256 pinned in scripts/mobilenetv2_corpus.py
MNV2_IN2_REV   := d626240be2538720e83103a0e1178d24aca8b12c
MNV2_IN2_URL   := https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/$(MNV2_IN2_REV)/imagenetv2-matched-frequency.tar.gz
# mlcommons/tiny v1.1 KWS sources (SHA256-pinned in scripts/prepare_kws.py)
KWS_BASE     := https://raw.githubusercontent.com/mlcommons/tiny/360bf095d4620057cbda8c73a507b2a61341c669/benchmark
KWS_MODELS   := training/keyword_spotting/trained_models
KWS_SOURCES  := kws_ref_model/saved_model.pb kws_ref_model/variables/variables.data-00000-of-00001 \
                kws_ref_model/variables/variables.index kws_ref_model.tflite
KWS_INPUT_CC := reference_submissions/keyword_spotting/kws/kws_input_data.cc
KWS01_LABELS := evaluation/datasets/kws01/y_labels.csv
# eembc/energyrunner: upstream's int8 kws01 bins (cross-check; pinned digest in scripts/kws_corpus.py)
EEMBC_KWS01  := https://raw.githubusercontent.com/eembc/energyrunner/cf7c2f2634608a7c0ea7458ab7cb3379f2863424/datasets/kws01
KWS_STAGE2_BOARD := results_board_kws_stage2
KWS_STAGE3_BOARD := results_board_kws_stage3
KWS_STAGE3_HOST  := results_kws_stage3_host
KWS_STAGE3_RUNS  := $(foreach p,a72 a53 unpinned,$(KWS_STAGE3_BOARD)_$(p) $(KWS_STAGE3_BOARD)_$(p)_repeat)
# board runs join the analysis once pulled (host-only before the board run)
KWS_STAGE3_BOARD_ARGS = $(if $(wildcard $(KWS_STAGE3_BOARD)_a72),--board $(KWS_STAGE3_RUNS) --stage2-board $(KWS_STAGE2_BOARD)_fp16)
KWS_STAGE4_BOARD := results_board_kws_stage4
KWS_STAGE4_HOST  := results_kws_stage4_host
KWS_STAGE4B_BOARD := results_board_kws_stage4b
# single-threaded NumPy front end, as Stage 3
STREAM_RUN = docker run --rm --platform $(PLATFORM) -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
             -e CONTAINER_IMAGE=$(IMAGE) -e CONTAINER_IMAGE_ID="$$(docker image inspect -f '{{.Id}}' $(IMAGE))" \
             -v "$(CURDIR)":/work -w /work $(IMAGE) python3 scripts/stream_eval.py --mode run --backend ort \
             --model artifacts/kws_ref_model_logits.onnx
DOCKER_RUN    = docker run --rm --platform $(PLATFORM) \
                -e CONTAINER_IMAGE=$(1) \
                -e CONTAINER_IMAGE_ID="$$(docker image inspect -f '{{.Id}}' $(1) 2>/dev/null)" \
                -v "$(CURDIR)":/work -w /work $(1)

.PHONY: build model bench bench-repeat bench-1024 validate test oracle verify evidence all convert-build convert resnet50 mobilenetv2 mobilenetv2-host mobilenetv2-corpus mobilenetv2-i8 mobilenetv2-refs mobilenetv2-contract mobilenetv2-analyze kws-build kws kws-host kws-logits kws-logits-host kws-corpus kws-i8 kws-corpus-host kws-corpus-contract kws-corpus-analyze kws-stage3-clips kws-stage3-tolerance kws-stage3-contract kws-stage3-host kws-stage3-analyze kws-stage4-streams kws-stage4-dev kws-stage4-tune kws-stage4-host kws-stage4-analyze capture-build kws-stage4b-analyze rknn-benchmark stream-build limits-anchors baseline-session baseline-analyze board-up board-wait board-busy board-sync board-run clean

build:
	docker build --platform $(PLATFORM) -t $(IMAGE) -f Dockerfile .

model: ## Generate deterministic ONNX model, input, reference, manifest
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/make_model.py

bench: ## 30 warmup + 200 iterations x 3 runs -> results/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort

bench-repeat: ## Independent repeat -> results_repeat/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort --out results_repeat

bench-1024: ## 30 warmup + 1024 iterations x 3 runs (MLPerf SingleStream-sized, NOT an MLPerf result) -> results_1024/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort --iterations 1024 --out results_1024

validate: ## Offline static checks (no numpy/onnx required)
	python3 scripts/validate_bundle.py

test: ## Unit tests (measurement boundaries, output validation, recompute) in-container
	$(call DOCKER_RUN,$(IMAGE)) python3 -m unittest discover -s tests -v

oracle: ## Independent NumPy forward pass + FP16 tolerance justification
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/reference_oracle.py

verify: ## Recompute summary stats from raw samples (stdlib-only, runs on host)
	python3 scripts/recompute_summary.py results results_repeat

evidence: ## Verify then package checksummed raw-evidence bundle -> evidence/
	python3 scripts/package_evidence.py

all: validate build model oracle test bench bench-repeat verify

convert-build: ## Build the optional RKNN conversion image (large download)
	docker build --platform $(PLATFORM) -t $(IMAGE_RKNN) -f Dockerfile.rknn .

convert: ## ONNX -> RKNN for rk3576 (gate G7; must not block G1-G6)
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py

resnet50: ## Issue #17 workload: fetch pinned zoo ResNet50 + image, reference/tolerance, convert
	mkdir -p artifacts conversion_logs
	test -f artifacts/resnet50-v2-7.onnx || curl -fsSL -o artifacts/resnet50-v2-7.onnx $(RN50_ONNX_URL)
	test -f artifacts/dog_224x224.jpg || curl -fsSL -o artifacts/dog_224x224.jpg $(RN50_IMAGE_URL)
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/prepare_resnet50.py \
		> conversion_logs/prepare_resnet50.log 2>&1 || { tail -n 30 conversion_logs/prepare_resnet50.log; exit 1; }
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/resnet50-v2-7.onnx --output artifacts/resnet50_rk3576.rknn \
		> conversion_logs/convert_resnet50.log 2>&1 || { tail -n 30 conversion_logs/convert_resnet50.log; exit 1; }
	tail -n 6 conversion_logs/convert_resnet50.log

mobilenetv2: ## Issue #38 workload: fetch pinned zoo MobileNetV2 + image, reference/tolerance, fp16 convert
	mkdir -p artifacts conversion_logs
	test -f artifacts/mobilenetv2-12.onnx || curl -fsSL -o artifacts/mobilenetv2-12.onnx $(MNV2_ONNX_URL)
	test -f artifacts/bell.jpg || curl -fsSL -o artifacts/bell.jpg $(MNV2_ZOO)/bell.jpg
	test -f artifacts/mobilenet_synset.txt || curl -fsSL -o artifacts/mobilenet_synset.txt $(MNV2_ZOO)/synset.txt
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/prepare_mobilenetv2.py \
		> conversion_logs/prepare_mobilenetv2.log 2>&1 || { tail -n 30 conversion_logs/prepare_mobilenetv2.log; exit 1; }
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/mobilenetv2-12.onnx --output artifacts/mobilenetv2_rk3576.rknn \
		> conversion_logs/convert_mobilenetv2.log 2>&1 || { tail -n 30 conversion_logs/convert_mobilenetv2.log; exit 1; }
	tail -n 6 conversion_logs/convert_mobilenetv2.log

mobilenetv2-host: ## Issue #38 host gate: ORT on the MobileNetV2 ONNX vs stored reference -> results_mobilenetv2_host/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort \
		--model artifacts/mobilenetv2-12.onnx --input artifacts/mobilenetv2_input.npy \
		--reference artifacts/mobilenetv2_reference.npy \
		--tolerance-basis artifacts/mobilenetv2_tolerance_justification.json \
		--out results_mobilenetv2_host

mobilenetv2-corpus: ## Issue #38 step 2b: pinned ImageNetV2 matched-frequency -> 1000-image eval subset + disjoint int8 calibration set
	mkdir -p artifacts/imagenetv2
	test -f artifacts/imagenetv2/imagenetv2-matched-frequency.tar.gz || \
		curl -fsSL -o artifacts/imagenetv2/imagenetv2-matched-frequency.tar.gz $(MNV2_IN2_URL)
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/mobilenetv2_corpus.py --stage select

mobilenetv2-i8: ## Issue #38 step 2b (after mobilenetv2-corpus): int8 RKNN, calibrated on the disjoint subset
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/mobilenetv2-12.onnx --output artifacts/mobilenetv2_i8_rk3576.rknn \
		--dataset artifacts/imagenetv2/calibration_dataset.txt \
		> conversion_logs/convert_mobilenetv2_i8.log 2>&1 || { tail -n 30 conversion_logs/convert_mobilenetv2_i8.log; exit 1; }
	tail -n 8 conversion_logs/convert_mobilenetv2_i8.log

mobilenetv2-refs: ## Issue #38 step 2b: ORT fp32 over the subset -> per-image references
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/mobilenetv2_eval.py --mode host

mobilenetv2-contract: ## Issue #38 step 2b (after mobilenetv2-i8, mobilenetv2-refs): per-image simulator contract -> artifacts/mobilenetv2_contract.json
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/mobilenetv2_eval.py --mode contract \
		> conversion_logs/mobilenetv2_contract.log 2>&1 || { tail -n 30 conversion_logs/mobilenetv2_contract.log; exit 1; }
	tail -n 12 conversion_logs/mobilenetv2_contract.log

mobilenetv2-analyze: ## Issue #38 step 2d: accuracy (Wilson), fp16 vs int8 (exact McNemar), host-vs-board, contract, latency
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/mobilenetv2_eval.py --mode analyze \
		$(if $(wildcard results_board_mobilenetv2_fp16),--fp16 results_board_mobilenetv2_fp16 results_board_mobilenetv2_fp16_repeat) \
		$(if $(wildcard results_board_mobilenetv2_i8),--i8 results_board_mobilenetv2_i8 results_board_mobilenetv2_i8_repeat) \
		--out results_mobilenetv2_analysis.json

kws-build: ## Build the KWS export image (TensorFlow + tf2onnx; issue #3)
	docker build --platform $(PLATFORM) -t $(IMAGE_KWS) -f Dockerfile.kws .

kws: ## Issue #3 slice: pinned MLPerf Tiny DS-CNN -> ONNX, input/reference/tolerance, RKNN
	mkdir -p artifacts/kws_src/kws_ref_model/variables conversion_logs
	for f in $(KWS_SOURCES); do \
		test -f artifacts/kws_src/$$f || curl -fsSL -o artifacts/kws_src/$$f $(KWS_BASE)/$(KWS_MODELS)/$$f || exit 1; \
	done
	test -f artifacts/kws_src/kws_input_data.cc || curl -fsSL -o artifacts/kws_src/kws_input_data.cc $(KWS_BASE)/$(KWS_INPUT_CC)
	$(call DOCKER_RUN,$(IMAGE_KWS)) python3 scripts/prepare_kws.py --stage export \
		> conversion_logs/prepare_kws_export.log 2>&1 || { tail -n 30 conversion_logs/prepare_kws_export.log; exit 1; }
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/prepare_kws.py --stage reference \
		> conversion_logs/prepare_kws_reference.log 2>&1 || { tail -n 30 conversion_logs/prepare_kws_reference.log; exit 1; }
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/kws_ref_model.onnx --output artifacts/kws_rk3576.rknn \
		> conversion_logs/convert_kws.log 2>&1 || { tail -n 30 conversion_logs/convert_kws.log; exit 1; }
	tail -n 6 conversion_logs/convert_kws.log

kws-host: ## Issue #3 host gate: ORT on the KWS ONNX vs stored reference -> results_kws_host/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort \
		--model artifacts/kws_ref_model.onnx --input artifacts/kws_input.npy \
		--reference artifacts/kws_reference.npy \
		--tolerance-basis artifacts/kws_tolerance_justification.json --out results_kws_host

kws-logits: ## Issue #3 Stage 1 (after make kws): softmax-stripped DS-CNN, logits reference + tolerance, RKNN
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/prepare_kws.py --stage logits \
		> conversion_logs/prepare_kws_logits.log 2>&1 || { tail -n 30 conversion_logs/prepare_kws_logits.log; exit 1; }
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/kws_ref_model_logits.onnx --output artifacts/kws_logits_rk3576.rknn \
		> conversion_logs/convert_kws_logits.log 2>&1 || { tail -n 30 conversion_logs/convert_kws_logits.log; exit 1; }
	tail -n 6 conversion_logs/convert_kws_logits.log

kws-logits-host: ## Issue #3 Stage 1 host gate: ORT logits vs stored reference logits -> results_kws_logits_host/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort \
		--model artifacts/kws_ref_model_logits.onnx --input artifacts/kws_input.npy \
		--reference artifacts/kws_reference_logits.npy \
		--tolerance-basis artifacts/kws_logits_tolerance_justification.json --out results_kws_logits_host

kws-corpus: ## Issue #3 Stage 2 (after make kws): TFDS-pinned Speech Commands v2 -> kws01 features + int8 calibration set
	mkdir -p artifacts/kws_src artifacts/kws01_eembc conversion_logs
	test -f artifacts/kws_src/kws01_y_labels.csv || curl -fsSL -o artifacts/kws_src/kws01_y_labels.csv $(KWS_BASE)/$(KWS01_LABELS)
	cut -d, -f1 artifacts/kws_src/kws01_y_labels.csv | while read f; do test -f artifacts/kws01_eembc/$$f || echo $$f; done \
		| xargs -P 8 -I{} curl -fsSL -o artifacts/kws01_eembc/{} $(EEMBC_KWS01)/{}
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/kws_corpus.py --stage fetch
	$(call DOCKER_RUN,$(IMAGE_KWS)) python3 scripts/kws_corpus.py --stage features \
		> conversion_logs/kws_corpus.log 2>&1 || { tail -n 30 conversion_logs/kws_corpus.log; exit 1; }
	tail -n 2 conversion_logs/kws_corpus.log

kws-i8: ## Issue #3 Stage 2 (after kws-logits, kws-corpus): int8 RKNN of the logits model, train-split calibration
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py \
		--model artifacts/kws_ref_model_logits.onnx --output artifacts/kws_logits_i8_rk3576.rknn \
		--dataset artifacts/kws_corpus/calibration_dataset.txt \
		> conversion_logs/convert_kws_logits_i8.log 2>&1 || { tail -n 30 conversion_logs/convert_kws_logits_i8.log; exit 1; }
	tail -n 7 conversion_logs/convert_kws_logits_i8.log

kws-corpus-host: ## Issue #3 Stage 2: ORT fp32 over the corpus -> per-clip references + results_kws_stage2_host_*/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/corpus_eval.py --mode host

kws-corpus-contract: ## Issue #3 Stage 2 (after kws-i8, kws-corpus-host): simulator per-clip contract -> artifacts/kws_stage2_contract.json
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/corpus_eval.py --mode contract \
		> conversion_logs/kws_stage2_contract.log 2>&1 || { tail -n 30 conversion_logs/kws_stage2_contract.log; exit 1; }
	grep -A3 '"atol_summary"' conversion_logs/kws_stage2_contract.log

kws-corpus-analyze: ## Issue #3 Stage 2: statistics from pulled board runs -> results_kws_stage2_analysis.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/corpus_eval.py --mode analyze \
		--fp16 $(KWS_STAGE2_BOARD)_fp16 $(KWS_STAGE2_BOARD)_fp16_repeat \
		--i8 $(KWS_STAGE2_BOARD)_i8 $(KWS_STAGE2_BOARD)_i8_repeat \
		--softmax $(KWS_STAGE2_BOARD)_softmax $(KWS_STAGE2_BOARD)_softmax_repeat \
		--out results_kws_stage2_analysis.json

kws-stage3-clips: ## Issue #3 Stage 3 (after make kws): kws01 WAVs + clip list from the test archive only, checked against Stage 2
	mkdir -p artifacts/kws_src
	test -f artifacts/kws_src/kws01_y_labels.csv || curl -fsSL -o artifacts/kws_src/kws01_y_labels.csv $(KWS_BASE)/$(KWS01_LABELS)
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/kws_corpus.py --stage clips

kws-stage3-tolerance: ## Issue #3 Stage 3 (needs Stage 2 test_features.npy): subset bundle + contract F tolerance (TF fp32 vs fp64)
	mkdir -p conversion_logs
	$(call DOCKER_RUN,$(IMAGE_KWS)) python3 scripts/pipeline_eval.py --mode tolerance \
		> conversion_logs/kws_stage3_tolerance.log 2>&1 || { tail -n 30 conversion_logs/kws_stage3_tolerance.log; exit 1; }
	grep -A2 '"scale":' conversion_logs/kws_stage3_tolerance.log

kws-stage3-contract: ## Issue #3 Stage 3 (after kws-logits, kws-corpus-host, kws-stage3-tolerance): -> artifacts/kws_stage3_contract.json
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/pipeline_eval.py --mode contract \
		> conversion_logs/kws_stage3_contract.log 2>&1 || { tail -n 30 conversion_logs/kws_stage3_contract.log; exit 1; }
	grep -A4 '"atol_L_summary"' conversion_logs/kws_stage3_contract.log

kws-stage3-host: ## Issue #3 Stage 3 host check: NumPy MFCC + ORT over the subset, invocation + repeat -> results_kws_stage3_host*/
	for d in $(KWS_STAGE3_HOST) $(KWS_STAGE3_HOST)_repeat; do \
		docker run --rm --platform $(PLATFORM) -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
			-e CONTAINER_IMAGE=$(IMAGE) -e CONTAINER_IMAGE_ID="$$(docker image inspect -f '{{.Id}}' $(IMAGE))" \
			-v "$(CURDIR)":/work -w /work $(IMAGE) python3 scripts/pipeline_eval.py --mode run --backend ort \
			--model artifacts/kws_ref_model_logits.onnx --placement host --out $$d || exit 1; \
	done

kws-stage3-analyze: ## Issue #3 Stage 3: contracts F and L, latency split from host + pulled board runs -> results_kws_stage3_analysis.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/pipeline_eval.py --mode analyze \
		--host $(KWS_STAGE3_HOST) $(KWS_STAGE3_HOST)_repeat $(KWS_STAGE3_BOARD_ARGS) --out results_kws_stage3_analysis.json

kws-stage4-streams: ## Issue #3 Stage 4 (after kws-stage3-clips): pinned dev + eval streams -> artifacts/kws_stage4/, manifests -> docs/kws_stage4/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/kws_corpus.py --stage fetch
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/stream_eval.py --mode build

kws-stage4-dev: ## Issue #3 Stage 4: ORT fp32 over the DEVELOPMENT stream (logits only) -> results_kws_stage4_dev_host/
	$(STREAM_RUN) --stream dev --out results_kws_stage4_dev_host

kws-stage4-tune: ## Issue #3 Stage 4: detection-parameter grid on the dev run -> docs/kws_stage4/frozen_parameters.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/stream_eval.py --mode tune --run results_kws_stage4_dev_host

kws-stage4-host: ## Issue #3 Stage 4 (after the freeze): ORT fp32 over the EVALUATION stream, invocation + repeat
	for d in $(KWS_STAGE4_HOST) $(KWS_STAGE4_HOST)_repeat; do \
		$(STREAM_RUN) --stream eval --params docs/kws_stage4/frozen_parameters.json --out $$d || exit 1; \
	done

kws-stage4-analyze: ## Issue #3 Stage 4: ledger, misses, false activations/h, latency, host vs board -> results_kws_stage4_analysis.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/stream_eval.py --mode analyze \
		--host $(KWS_STAGE4_HOST) $(KWS_STAGE4_HOST)_repeat \
		$(if $(wildcard $(KWS_STAGE4_BOARD)),--board $(KWS_STAGE4_BOARD) $(KWS_STAGE4_BOARD)_repeat) \
		--out results_kws_stage4_analysis.json

capture-build: ## Issue #3 Stage 4b: ea_capture (edge-audio submodule + ALSA adapter) for the board -> artifacts/
	./scripts/build_capture.sh

kws-stage4b-analyze: ## Issue #3 Stage 4b: integrity, clock mapping, latency, vs Stage 4, from pulled board runs -> results_kws_stage4b_analysis.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/live_eval.py --mode analyze \
		--soak $(KWS_STAGE4B_BOARD)_soak --ambient $(KWS_STAGE4B_BOARD)_ambient \
		--inject $(KWS_STAGE4B_BOARD)_inject $(KWS_STAGE4B_BOARD)_inject_repeat --stage4 $(KWS_STAGE4_BOARD) \
		$(if $(wildcard $(KWS_STAGE4B_BOARD)_playback),--playback $(KWS_STAGE4B_BOARD)_playback \
		--reference artifacts/kws_stage4/eval_stream.wav) \
		--out results_kws_stage4b_analysis.json

rknn-benchmark: ## Issue #18: build the unmodified vendor rknn_benchmark (v2.3.2) for the board -> artifacts/
	./scripts/build_rknn_benchmark.sh

stream-build: ## Issue #20: build the unmodified STREAM 5.10 (OpenMP) for the board -> artifacts/stream
	./scripts/build_stream.sh

BASELINE_CONFIG := configs/baseline-rock4d.json
BASELINE_EVID   := results_board_baseline

baseline-session: ## Issue #107 (bench host, board + FNB58 capture running): every window of $(BASELINE_CONFIG), then golden, vendor control, versions, evidence pull
	BASELINE_CONFIG=$(BASELINE_CONFIG) EVID=$(BASELINE_EVID) scripts/baseline_session.sh run

baseline-analyze: ## Issue #107: latency, throughput, power, energy per inference, accuracy -> $(BASELINE_EVID)/summary.json
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/baseline_analyze.py report --config $(BASELINE_CONFIG) \
		--evid $(BASELINE_EVID) --log $(BASELINE_EVID)/session_capture.jsonl --out $(BASELINE_EVID)/summary.json

# Board access (issue #118): address and checkout in configs/board.env; BOARD=... overrides.
BOARD_TIMEOUT ?= 300
REF ?= HEAD

board-up: ## Exit 0 if the board answers ping and batch-mode ssh
	scripts/board.sh up

board-wait: ## Block until the board is up after a reboot (BOARD_TIMEOUT=300 s)
	scripts/board.sh wait $(BOARD_TIMEOUT)

board-busy: ## Exit 0 (and list them) if another job holds the shared board, 1 if idle; run before any measured session
	scripts/board.sh busy

board-sync: ## Bundle + scp + detached checkout of REF (default HEAD) on the board, verified; refused if busy or dirty
	scripts/board.sh sync $(REF)

board-run: ## Run CMD='...' in the board's harness checkout
	@test -n "$$CMD" || { echo "usage: make board-run CMD='...'" >&2; exit 2; }
	scripts/board.sh run "$$CMD"

limits-anchors: ## Issue #104: four deterministic anchor models (sync/compute/memory/datamove) -> ONNX, input, reference, tolerance, RKNN
	mkdir -p artifacts conversion_logs
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/make_limits_anchors.py \
		> conversion_logs/limits_anchors.log 2>&1 || { tail -n 30 conversion_logs/limits_anchors.log; exit 1; }
	tail -n 30 conversion_logs/limits_anchors.log

clean:
	rm -rf artifacts results results_repeat results_kws_host results_kws_logits_host results_kws_stage2_host_* results_kws_stage3_host* results_kws_stage4_* conversion_logs
