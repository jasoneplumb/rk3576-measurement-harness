# RK3576 measurement harness — host-phase targets.
# All Python runs inside the pinned Ubuntu 22.04 x86-64 container for reproducibility.

IMAGE        := rkbase:latest
IMAGE_RKNN   := rkbase-convert:latest
PLATFORM     := linux/amd64
DOCKER_RUN    = docker run --rm --platform $(PLATFORM) \
                -e CONTAINER_IMAGE=$(1) \
                -v "$(CURDIR)":/work -w /work $(1)

.PHONY: build model bench bench-repeat validate all convert-build convert clean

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

all: validate build model bench bench-repeat

convert-build: ## Build the optional RKNN conversion image (large download)
	docker build --platform $(PLATFORM) -t $(IMAGE_RKNN) -f Dockerfile.rknn .

convert: ## ONNX -> RKNN for rk3576 (gate G7; must not block G1-G6)
	$(call DOCKER_RUN,$(IMAGE_RKNN)) python3 scripts/convert_rknn.py

clean:
	rm -rf artifacts results results_repeat conversion_logs
