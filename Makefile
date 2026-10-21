# RK3576 measurement harness — host-phase targets.
# All Python runs inside the pinned Ubuntu 22.04 x86-64 container for reproducibility.

IMAGE        := rkbase:latest
IMAGE_RKNN   := rkbase-convert:latest
IMAGE_KWS    := rkbase-kws:latest
PLATFORM     := linux/amd64
# rknn_model_zoo examples/resnet sources (SHA256-pinned in scripts/prepare_resnet50.py)
RN50_ONNX_URL  := https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/ResNet/resnet50-v2-7.onnx
RN50_IMAGE_URL := https://raw.githubusercontent.com/airockchip/rknn_model_zoo/837db8e992815ff8647eadb709f07067f4bc3a71/examples/resnet/model/dog_224x224.jpg
# mlcommons/tiny v1.1 KWS sources (SHA256-pinned in scripts/prepare_kws.py)
KWS_BASE     := https://raw.githubusercontent.com/mlcommons/tiny/360bf095d4620057cbda8c73a507b2a61341c669/benchmark
KWS_MODELS   := training/keyword_spotting/trained_models
KWS_SOURCES  := kws_ref_model/saved_model.pb kws_ref_model/variables/variables.data-00000-of-00001 \
                kws_ref_model/variables/variables.index kws_ref_model.tflite
KWS_INPUT_CC := reference_submissions/keyword_spotting/kws/kws_input_data.cc
DOCKER_RUN    = docker run --rm --platform $(PLATFORM) \
                -e CONTAINER_IMAGE=$(1) \
                -e CONTAINER_IMAGE_ID="$$(docker image inspect -f '{{.Id}}' $(1) 2>/dev/null)" \
                -v "$(CURDIR)":/work -w /work $(1)

.PHONY: build model bench bench-repeat validate test oracle verify evidence all convert-build convert resnet50 kws-build kws kws-host kws-logits kws-logits-host rknn-benchmark clean

build:
	docker build --platform $(PLATFORM) -t $(IMAGE) -f Dockerfile .

model: ## Generate deterministic ONNX model, input, reference, manifest
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/make_model.py

bench: ## 30 warmup + 200 iterations x 3 runs -> results/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort

bench-repeat: ## Independent repeat -> results_repeat/
	$(call DOCKER_RUN,$(IMAGE)) python3 scripts/benchmark.py --backend ort --out results_repeat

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

rknn-benchmark: ## Issue #18: build the unmodified vendor rknn_benchmark (v2.3.2) for the board -> artifacts/
	./scripts/build_rknn_benchmark.sh

clean:
	rm -rf artifacts results results_repeat results_kws_host results_kws_logits_host conversion_logs
