#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
target="$root/SAMOT"
tag=v1.0.1
revision=ed78892928229ef218e2a34ca8f3848877f783e2
if [[ ! -e "$target" ]]; then
  git clone --depth 1 --branch "$tag" https://github.com/happylife-pk/SAMOT.git "$target"
fi

if [[ "$(git -C "$target" rev-parse --show-toplevel 2>/dev/null)" != "$target" ]] ||
   [[ "$(git -C "$target" rev-parse HEAD)" != "$revision" ]]; then
  printf 'Expected official SAMOT %s (%s) at %s. Move the existing directory aside and rerun.\n' \
    "$tag" "$revision" "$target" >&2
  exit 1
fi
if ! git -C "$target" diff --quiet HEAD; then
  printf 'The SAMOT checkout has tracked changes. Use a clean checkout of %s.\n' "$tag" >&2
  exit 1
fi
printf 'Using SAMOT %s at %s\n' "$tag" "$target"
