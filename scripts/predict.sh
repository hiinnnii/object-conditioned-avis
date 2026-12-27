#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
source scripts/local_environment.sh
exec "$SAMOT_ENV/bin/python" -m scripts.predict_video "$@"
