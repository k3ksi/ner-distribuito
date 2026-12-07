#!/usr/bin/env bash
# Esecuzione principale: worker in container Docker (mode richiesto).
# Richiede: Python 3.14 con venv .venv e Docker con docker compose v2.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src
python -m ner_system.main --mode docker --workers 2 --rounds 2 --epochs 4 --run-name run1
