#!/bin/sh
set -eu

# Render runs this from the repository root. Keep the existing start command.
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --project deploy/render --locked --python 3.11 --no-dev
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('Qdrant/all-MiniLM-L6-v2-onnx', revision='d13954661f83248295ba75c1ed411eef3b7b936e', local_dir='embedding-model', allow_patterns=['model.onnx', '*.json', 'vocab.txt'])"
