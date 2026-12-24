# Makefile for AI Voice Receptionist
# Usage: make <target>
# Targets: setup, download-models, run, test, lint

PYTHON := .venv/bin/python
PIP    := .venv/bin/pip
RUFF   := .venv/bin/ruff
PYTEST := .venv/bin/pytest

# Piper model directory
MODELS_DIR := models/piper
PIPER_BASE  := https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0

.PHONY: setup download-models run test lint clean

## Create venv and install all dependencies
setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements-dev.txt
	@echo ""
	@echo "✅  Setup complete."
	@echo "    Copy .env.example → .env and add your GROQ_API_KEY."
	@echo "    Then run: make download-models && make run"
	@echo ""
	@echo "    To enable streaming TTS (optional):"
	@echo "      sudo apt install espeak-ng"
	@echo "    Then set STREAMING_STT=0 or BARGE_IN=1 in .env."

## Download Piper voice models (~120 MB total)
download-models:
	mkdir -p $(MODELS_DIR)
	@echo "Downloading EN voice…"
	curl -fL "$(PIPER_BASE)/en/en_US/lessac/medium/en_US-lessac-medium.onnx" \
	     -o $(MODELS_DIR)/en_US-lessac-medium.onnx
	curl -fL "$(PIPER_BASE)/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json" \
	     -o $(MODELS_DIR)/en_US-lessac-medium.onnx.json
	@echo "Downloading HI voice…"
	curl -fL "$(PIPER_BASE)/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx" \
	     -o $(MODELS_DIR)/hi_IN-pratham-medium.onnx
	curl -fL "$(PIPER_BASE)/hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx.json" \
	     -o $(MODELS_DIR)/hi_IN-pratham-medium.onnx.json
	@echo "Downloading MR voice…"
	curl -fL "$(PIPER_BASE)/mr/mr_IN/google/medium/mr_IN-google-medium.onnx" \
	     -o $(MODELS_DIR)/mr_IN-google-medium.onnx
	curl -fL "$(PIPER_BASE)/mr/mr_IN/google/medium/mr_IN-google-medium.onnx.json" \
	     -o $(MODELS_DIR)/mr_IN-google-medium.onnx.json
	@echo "✅  Models downloaded to $(MODELS_DIR)/"

## Start the development server on http://localhost:8000
run:
	$(PYTHON) -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

## Run the test suite
test:
	$(PYTEST) -q

## Run linter (ruff) over all Python source files
lint:
	$(RUFF) check app.py core_loop.py receptionist.py tests/

## Remove generated artefacts (temp files, DB, bytecode)
clean:
	find . -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -f calls.db reply.wav
	@echo "✅  Cleaned."
