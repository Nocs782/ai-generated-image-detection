#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

for run in cnn-baseline cnn-augmented cnn-224 convnextv2 mambavision; do
    case "$run" in
        cnn-baseline|cnn-augmented) environment=.venv; device=cpu; batch=64 ;;
        convnextv2) environment=.venv-gpu; device=cuda; batch=16 ;;
        *) environment=.venv-mamba; device=cuda; batch=16 ;;
    esac
    checkpoint="checkpoints/$run/best.pt"
    "$environment/bin/python" evaluate.py "$checkpoint" --device "$device" --batch-size "$batch"
    "$environment/bin/python" evaluate.py "$checkpoint" --device "$device" --batch-size "$batch" --dataset genimage
    "$environment/bin/python" evaluate.py "$checkpoint" --device "$device" --batch-size "$batch" --dataset genimage --genimage-32px
done

for run in genimage-small-cnn-224-fold-4 genimage-convnextv2-tiny-fold-2 genimage-mambavision-t-fold-1; do
    .venv-mamba/bin/python evaluate.py "checkpoints/$run/best.pt" --device cuda --dataset cifake
done
