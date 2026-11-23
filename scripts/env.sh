#!/usr/bin/env bash
# Source this file. bootstrap.sh cannot change its parent's environment.
_tlcn_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-tilelang}" in
  tilelang) _tlcn_venv="$_tlcn_root/.venv-tilelang" ;;
  both) _tlcn_venv="$_tlcn_root/.venv-both" ;;
  *) echo 'usage: source scripts/env.sh [tilelang|both]' >&2; return 2 ;;
esac
if [[ ! -f "$_tlcn_venv/bin/activate" ]]; then
  echo "Missing environment: $_tlcn_venv; run scripts/bootstrap.sh first" >&2
  return 1
fi
unset PYTHONPATH PYTHONHOME
source "$_tlcn_venv/bin/activate"
export UV_PROJECT_ENVIRONMENT="$_tlcn_venv"
export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export PATH="$ASCEND_HOME_PATH/bin:$PATH"
# Python and the formally installed ptoas 0.72 take precedence over CANN tools.
export PATH="$_tlcn_venv/bin:$PATH"
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCH_WARM_POOL=0
unset _tlcn_root _tlcn_venv
