#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps -e .
export PATH="$PWD/.venv/bin:$PATH"
build_preset="${1:-linux-release}"
cmake --preset "$build_preset"
cmake --build --preset "$build_preset" --parallel
ctest --preset "$build_preset"
python -m visionmesh doctor
