#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
for split in train dev; do
    build/crispnlp-ner-data he "inputs/he-$split.conllu" "inputs/he-$split.biose" > "inputs/he-$split.jsonl"
    build/crispnlp-ner-data fa "inputs/fa-$split.conll" > "inputs/fa-$split.jsonl"
done
for lang in ar he fa; do
    build/crispnlp train-ner "$lang" "inputs/$lang-train.jsonl" > "out/$lang.ner"
    shasum -a 256 "out/$lang.ner"
    build/crispnlp evaluate-ner "$lang" "inputs/$lang.gguf" "out/$lang.ner" \
      "inputs/$lang-dev.jsonl" | tee "out/$lang.ner.metrics.tsv"
done
