#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
profile="${1:-tilelang}"
case "$profile" in
  tilelang) environment="$project_root/.venv-tilelang"; extra=() ;;
  both) environment="$project_root/.venv-both"; extra=(--extra triton) ;;
  *) echo "usage: $0 [tilelang|both] [uv sync flags]" >&2; exit 2 ;;
esac
shift "$(( $# > 0 ? 1 : 0 ))"
cd "$project_root"
if [[ -f "$environment/pyvenv.cfg" ]] && grep -qi 'include-system-site-packages *= *true' "$environment/pyvenv.cfg"; then
  mkdir -p "$project_root/tmp/environment-backups"
  mv -- "$environment" "$project_root/tmp/environment-backups/$(basename "$environment")-$(date +%Y%m%d%H%M%S)"
fi
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
export UV_PROJECT_ENVIRONMENT="$environment"
# TileLang keeps its existing native build through an isolated PEP 660 install.
# Its build-system installs its own build tools; this project's dev group does
# not need to duplicate them. PTOAS is installed from its pinned release wheel.
uv sync --frozen "${extra[@]}" "$@"
if [[ "$profile" == both ]]; then
  # Both wheels own parts of the triton namespace. Triton-Ascend must be
  # installed last so its compiler can handle Ascend binary_extensions.
  uv sync --frozen --extra triton --reinstall-package triton-ascend "$@"
fi
"$environment/bin/python" "$project_root/scripts/check_env.py" --profile "$profile"
echo "Interpreter: $environment/bin/python"
echo "Activate shell tools with: source $project_root/scripts/env.sh $profile"
