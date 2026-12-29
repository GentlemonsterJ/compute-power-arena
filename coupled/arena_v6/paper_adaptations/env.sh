source "$(dirname "${BASH_SOURCE[0]}")/../../benchmark_v2/env.sh"
export PAPER=arena_v6/paper_adaptations
export PY="${PAPER_PYTHON:-$(command -v python)}"
export RUN=arena_v6.paper_adaptations
