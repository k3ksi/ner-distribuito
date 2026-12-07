#!/usr/bin/env bash
# Esecuzione senza Docker: stessi worker come processi Python multipli
# (multiprocessing). Utile per verificare la pipeline su macchine senza
# container; la consegna ufficiale usa scripts/run_docker.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONPATH=src
python -m ner_system.main --mode local --workers 2 --rounds 1 --run-name run_local
