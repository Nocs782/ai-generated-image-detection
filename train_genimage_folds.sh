#!/usr/bin/env bash
set -eu
exec "$(dirname -- "${BASH_SOURCE[0]}")/scripts/train_genimage_folds.sh" "$@"
