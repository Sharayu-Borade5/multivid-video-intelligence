.PHONY: help install install-dev lint format test test-unit test-integration test-gpu \
        train evaluate export docker-build docker-push clean benchmark profile

PYTHON     := python
PIP        := pip
PYTEST     := pytest
PROJECT    := multivid
GPU        ?= 0
PORT       ?= 8000
WORKERS    ?= 4

# ─── Help ──────────────────────────────────────────────────────────────────────

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	  awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-22s\033[0m %s\n", $$1, $$2}'

# ─── Installation ─────────────────────────────────────────────────────────────

install:  ## Install production dependencies
	$(PIP) install -e .

install-dev:  ## Install dev + API dependencies
	$(PIP) install -e ".[dev,api,streaming]"
	pre-commit install

install-full:  ## Install all optional dependencies
	$(PIP) install -e ".[dev,api,streaming,trt,wandb]"

# ─── Code Quality ──────────────────────────────────────────────────────────────

lint:  ## Run ruff + mypy
	ruff check $(PROJECT)/ tests/
	mypy $(PROJECT)/ --ignore-missing-imports

format:  ## Auto-format with black + isort
	black $(PROJECT)/ tests/ scripts/
	isort $(PROJECT)/ tests/ scripts/

format-check:  ## Check formatting without modifying
	black --check $(PROJECT)/ tests/
	isort --check-only $(PROJECT)/ tests/

# ─── Testing ──────────────────────────────────────────────────────────────────

test: test-unit  ## Run unit tests (default)

test-unit:  ## Run unit tests (CPU, fast)
	$(PYTEST) tests/unit/ -v --cov=$(PROJECT) --cov-report=term-missing -x

test-integration:  ## Run integration tests (requires Redis)
	$(PYTEST) tests/integration/ -v --timeout=300

test-gpu:  ## Run GPU tests (requires CUDA)
	$(PYTEST) tests/ -m gpu -v --timeout=600

test-all:  ## Run full test suite
	$(PYTEST) tests/ -v --cov=$(PROJECT) --cov-report=html -x

test-fast:  ## Run only fast tests
	$(PYTEST) tests/ -m "not slow and not gpu" -v

# ─── Training ─────────────────────────────────────────────────────────────────

pretrain:  ## Pre-train fusion transformer (8 GPU)
	torchrun --nproc_per_node=8 scripts/pretrain_fusion.py \
	  --config configs/pretrain/fusion_base.yaml \
	  --output checkpoints/fusion_base_v1 \
	  --amp

train:  ## Fine-tune on target dataset
	torchrun --nproc_per_node=$(GPUS) scripts/train.py \
	  --config configs/$(CONFIG) \
	  --amp

# ─── Evaluation ───────────────────────────────────────────────────────────────

evaluate:  ## Run evaluation on val set
	$(PYTHON) scripts/evaluate.py \
	  --checkpoint checkpoints/best.pt \
	  --config configs/default.yaml \
	  --split val

benchmark:  ## Run inference benchmark (latency + throughput)
	$(PYTHON) scripts/benchmark_inference.py \
	  --checkpoint checkpoints/best.pt \
	  --batch_sizes 1 4 8 16 \
	  --precision fp16 int8

# ─── Model Export ─────────────────────────────────────────────────────────────

export-onnx:  ## Export model to ONNX
	$(PYTHON) scripts/export.py \
	  --checkpoint checkpoints/best.pt \
	  --format onnx \
	  --output deployment/onnx/multivid.onnx

export-trt:  ## Export to TensorRT (requires TRT)
	$(PYTHON) scripts/export.py \
	  --checkpoint checkpoints/best.pt \
	  --format trt \
	  --precision fp16 \
	  --output deployment/trt/

# ─── Serving ──────────────────────────────────────────────────────────────────

serve:  ## Start API server (development)
	uvicorn multivid.api.app:app \
	  --host 0.0.0.0 --port $(PORT) \
	  --workers 1 --reload --log-level debug

serve-prod:  ## Start API server (production)
	uvicorn multivid.api.app:app \
	  --host 0.0.0.0 --port $(PORT) \
	  --workers $(WORKERS) \
	  --log-config configs/logging.yaml

# ─── Docker ───────────────────────────────────────────────────────────────────

docker-build:  ## Build Docker image
	docker build -t multivid:latest \
	  --build-arg BUILDKIT_INLINE_CACHE=1 .

docker-run:  ## Run Docker container with GPU
	docker run --gpus all -p $(PORT):8000 \
	  -v ./checkpoints:/app/checkpoints:ro \
	  multivid:latest

docker-compose-up:  ## Start full stack (API + Kafka + Redis + Monitoring)
	docker compose up -d

docker-compose-down:  ## Stop full stack
	docker compose down

# ─── Utilities ────────────────────────────────────────────────────────────────

clean:  ## Remove build artifacts and caches
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name "*.egg-info"  -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null; true
	find . -type d -name "htmlcov"     -exec rm -rf {} + 2>/dev/null; true
	rm -f coverage.xml .coverage

profile:  ## Profile inference with PyTorch Profiler
	$(PYTHON) scripts/profile_inference.py \
	  --checkpoint checkpoints/best.pt \
	  --output profiler_results/

tensorboard:  ## Launch TensorBoard on training logs
	tensorboard --logdir checkpoints/ --port 6006

mlflow-ui:  ## Launch MLflow UI
	mlflow ui --host 0.0.0.0 --port 5000
