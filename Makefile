# RK3576 measurement harness — host-phase targets.
# All Python runs inside the pinned Ubuntu 22.04 x86-64 container for reproducibility.

IMAGE        := rkbase:latest
IMAGE_RKNN   := rkbase-convert:latest
PLATFORM     := linux/amd64
# rknn_model_zoo examples/resnet sources (SHA256-pinned in scripts/prepare_resnet50.py)
RN50_ONNX_URL  := https://ftrg.zbox.filez.com/v2/delivery/data/95f00b0fc900458ba134f8b180b3f7a1/examples/ResNet/resnet50-v2-7.onnx
RN50_IMAGE_URL := https://raw.githubusercontent.com/airockchip/rknn_model_zoo/837db8e992815ff8647eadb709f07067f4bc3a71/examples/resnet/model/dog_224x224.jpg
DOCKER_RUN    = docker run --rm --platform $(PLATFORM) \
                -e CONTAINER_IMAGE=$(1) \
                -e CONTAINER_IMAGE_ID="$$(docker image inspect -f '{{.Id}}' $(1) 2>/dev/null)" \
                -v "$(CURDIR)":/work -w /work $(1)

.PHONY: build model bench bench-repeat validate test oracle verify evidence all convert-build convert resnet50 rknn-benchmark clean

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

rknn-benchmark: ## Issue #18: build the unmodified vendor rknn_benchmark (v2.3.2) for the board -> artifacts/
	./scripts/build_rknn_benchmark.sh

clean:
	rm -rf artifacts results results_repeat conversion_logs
