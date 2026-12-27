#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  train|predict) task="$1"; shift ;;
  *) printf 'Usage: bash scripts/run.sh {train|predict} [arguments]\n' >&2; exit 2 ;;
esac
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
source scripts/local_environment.sh
exec "$SAMOT_ENV/bin/python" -m "object_conditioned_avis.$task" "$@"
