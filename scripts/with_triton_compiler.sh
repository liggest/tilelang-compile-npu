#!/usr/bin/env bash
# Scope the compiler override to this Triton process; leave TileLang/bisheng alone.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -eq 0 ]]; then
  echo "usage: $0 command [args...]" >&2
  exit 2
fi
export CC="$script_dir/triton-cxx20"
export CXX="$script_dir/triton-cxx20"
exec "$@"
