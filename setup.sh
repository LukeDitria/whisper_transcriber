#!/usr/bin/env bash
# One-time setup on Linux/macOS: creates .venv and installs everything.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# PyPI torch wheels on Linux already include CUDA; macOS gets the MPS build.
.venv/bin/python -m pip install -e .
echo
echo "Done. Start the web app with ./run_web.sh"
