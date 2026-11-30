#!/usr/bin/env bash
# Source this file to activate the project environment.
_tlcn_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-default}" in
  default) _tlcn_venv="$_tlcn_root/.venv" ;;
  both) _tlcn_venv="$_tlcn_root/.venv-both" ;;
  *) echo 'usage: source scripts/env.sh [default|both]' >&2; return 2 ;;
esac
if [[ ! -f "$_tlcn_venv/bin/activate" ]]; then
  echo "Missing environment: $_tlcn_venv; run uv sync or scripts/bootstrap.sh first" >&2
  return 1
fi
source "$_tlcn_venv/bin/activate"
export UV_PROJECT_ENVIRONMENT="$_tlcn_venv"
# Prefer installed wheels over CANN-bundled PTOAS, while keeping CANN libraries.
# Remove this project's previous venv entries when changing environments.
_tlcn_pythonpath="$("$_tlcn_venv/bin/python" -I - "$_tlcn_root" <<'PYTHON'
import os
import sys
import sysconfig

prefix = sys.argv[1] + os.sep + ".venv"
paths = os.environ.get("PYTHONPATH", "")
paths = paths.split(os.pathsep) if paths else []
paths = [p for p in paths if not (p.startswith(prefix) and p.endswith("/site-packages"))]
print(os.pathsep.join([sysconfig.get_path("purelib"), *paths]))
PYTHON
)"
export PYTHONPATH="$_tlcn_pythonpath"
export TORCHINDUCTOR_COMPILE_THREADS=1
export TORCH_WARM_POOL=0
unset _tlcn_root _tlcn_venv _tlcn_pythonpath
