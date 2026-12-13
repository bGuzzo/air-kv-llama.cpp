#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! -r $1 ]]; then
    echo "Usage from repo root: bash benchmark.sh <Qwen3.5-4B-or-9B.gguf>" >&2
    exit 1
fi

model=$1
text=./wikitext-2-raw/wiki.test.raw
sh llama.cpp/scripts/get-wikitext-2.sh
mkdir -p benchmarks
log=$(mktemp benchmarks/kv-map.XXXXXX)

run() {
    local label=$1
    shift
    printf '\n=== %s ===\n' "$label"
    ./build/bin/llama-perplexity -m "$model" -f "$text" \
        -ngl 99 -c 4096 -b 512 -ub 512 -ctk f16 -ctv f16 -fa on \
        --chunks 1 "$@"
}

{
    printf 'Model: %s\n' "$model"
    run baseline
    run first-2 --kv-map 0,0,2,3,4,5,6,7
    run first-3 --kv-map 0,0,0,3,4,5,6,7
    run first-4 --kv-map 0,0,0,0,4,5,6,7
    run first-5 --kv-map 0,0,0,0,0,5,6,7
} 2>&1 | tee "$log"
printf '\nSaved to %s\n' "$log"
