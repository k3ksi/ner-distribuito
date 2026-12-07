#!/usr/bin/env bash
# Rigenera il wheelhouse wheels/ usato dal build Docker offline e
# deterministico (Dockerfile.worker). I wheel cp314/manylinux non sono
# portabili e superano il limite di 100 MB/file di GitHub: per questo non
# sono nel repository pubblico e vanno generati localmente.
# Richiede: Python 3.14 su Linux x86_64 (la stessa piattaforma dei container).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-.venv/bin/python}"
mkdir -p wheels
"$PY" -m pip download "torch==2.15.0+cpu" -d wheels --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip download -r requirements.txt -d wheels --extra-index-url https://download.pytorch.org/whl/cpu
echo "wheelhouse pronto in wheels/ ($(ls wheels | wc -l) file)"
