#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for lang in grc he; do
    model="out/$lang.split.morph"
    dev="inputs/$lang-dev.conllu"
    build/crispnlp train-split "$lang" "inputs/$lang-fit.conllu" > "$model"
    shasum -a 256 "$model"
    build/crispnlp evaluate "$lang" "$model" "$dev" | tee "out/$lang.split.metrics.tsv"
    build/crispnlp evaluate-pipeline "$lang" "inputs/$lang.gguf" "$model" "$dev" |
        tee "out/$lang.split.pipeline.metrics.tsv"
    for variant in "$lang" "$lang.split"; do
        build/crispnlp audit "$lang" "inputs/$lang.gguf" "out/$variant.morph" "$dev" |
            tee "out/$variant.audit.metrics.tsv"
    done
    build/crispnlp surfaces "$lang" "$dev" > "out/$lang.surfaces.jsonl"
done
