#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$(realpath "$0")")/.."
source arena_v7/env.sh
"$PY" -m experiment_a.run --smoke --workers 12
"$PY" -m unittest -v experiment_a.test_a
"$PY" -m experiment_a.analyze --smoke
"$PY" -m experiment_a.run --workers "${WORKERS:-26}"
"$PY" -m experiment_a.analyze --workers 8
source benchmark_v2/env.sh
python -m experiment_a.overlap
python -m experiment_a.export
