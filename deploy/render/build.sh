#!/bin/sh
set -eu

# Render runs this from the repository root. Keep the existing start command.
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --project deploy/render --locked --python 3.11 --no-dev
.venv/bin/python -c "from src.embeddings import CORE_MODEL, _get_model; _get_model(CORE_MODEL).save('embedding-model')"
