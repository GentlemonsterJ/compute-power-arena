#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
case "${1:-five}" in
    five) exec make evaluate ;;
    --legacy) ;;
    *) echo "Usage: bash reproduce.sh [five|--legacy]" >&2; exit 2 ;;
esac
workers="${WORKERS:-24}"
mkdir -p results/original data/{raw,processed,synthetic} tables figures
python experiments/fetch.py
python experiments/original.py --smoke --workers 4 > results/original/smoke.log
python experiments/original.py --workers "$workers" --save-all > results/original/full.log
python experiments/compare.py | tee results/original/check.log
python experiments/table4.py
python experiments/milp_smoke.py
python -m src.data_adapter.prepare | tee data/processed/preparation.log
python -m experiments.calibrate
make test | tee results/tests.log
python -m experiments.gpu --smoke --workers "$workers" > results/smoke_gpu.log
python -m experiments.gpu --workers "$workers" | tee results/gpu.log
python -m experiments.identities --workers "$workers" | tee results/identities.log
python -m experiments.audit | tee results/audit.log
python -m experiments.tables
python -m experiments.figures
python -m experiments.collection
python -m experiments.verify
