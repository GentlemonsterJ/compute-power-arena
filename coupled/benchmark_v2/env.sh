# Source from a Bash shell with the Python environment activated.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || return
export PYTHONPATH="$PWD/benchmark_v2:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
