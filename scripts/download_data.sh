#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

download() {
    local url=$1 target=$2
    if [[ -f $target ]]; then
        return
    fi
    curl --fail --location --retry 3 --continue-at - --output "$target.partial" "$url"
    mv -- "$target.partial" "$target"
}

case "${1:-}" in
    cifake)
        if [[ ! -f archive.zip ]]; then
            if ! command -v kaggle >/dev/null; then
                printf '%s\n' 'Install and configure the Kaggle CLI or place archive.zip in the repository root.' >&2
                exit 1
            fi
            directory=data/downloads/cifake
            mkdir -p -- "$directory"
            kaggle datasets download birdy654/cifake-real-and-ai-generated-synthetic-images -p "$directory" --force
            mv -- "$directory/cifake-real-and-ai-generated-synthetic-images.zip" archive.zip
        fi
        ;;
    genimage-test)
        revision=71c983e6262684bc2c6b6af99582e8f568c259a5
        download "https://huggingface.co/datasets/jzousz/GenImage/resolve/$revision/genimage_test.zip" genimage_test.zip
        ;;
    genimage-train)
        directory=data/downloads/genimage-train
        mkdir -p -- "$directory"
        source_and_shards=$(python -c 'from src.prepare_genimage_train import SOURCE, REVISION, SHARDS; print(SOURCE + "/resolve/" + REVISION + "/data"); print(*SHARDS, sep="\n")')
        mapfile -t files <<< "$source_and_shards"
        for shard in "${files[@]:1}"; do
            download "${files[0]}/$shard" "$directory/$shard"
        done
        ;;
    *)
        printf 'Usage: %s {cifake|genimage-test|genimage-train}\n' "$0" >&2
        exit 2
        ;;
esac
