source "$(dirname "${BASH_SOURCE[0]}")/../arena_v6/paper_adaptations/env.sh"
export CUDA_VISIBLE_DEVICES='' PYTHONUNBUFFERED=1
export V7_SOCKET="${V7_SOCKET:-${XDG_RUNTIME_DIR:-$HOME/.cache}/compute-power-arena/choose.sock}"
