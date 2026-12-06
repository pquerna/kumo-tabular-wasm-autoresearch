#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-.cache/venv/bin/python}"
exec "$PYTHON" model/pack_kumo.py "$@"
