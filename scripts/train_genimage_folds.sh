#!/usr/bin/env bash
set -eu

if [[ $# -ne 1 || ! ${1:-} =~ ^(small-cnn-224|convnextv2-tiny|mambavision-t)$ ]]; then
    printf 'Usage: %s {small-cnn-224|convnextv2-tiny|mambavision-t}\n' "$0" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model=$1

for fold in 1 2 3 4 5; do
    .venv-mamba/bin/python -u train.py \
        --dataset genimage --model "$model" --fold "$fold" \
        --device cuda --amp --augment --batch-size 16 --workers 2 \
        --epochs 20 --lr 0.0001 \
        --output "runs/genimage-$model-fold-$fold"
done
