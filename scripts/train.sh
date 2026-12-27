#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
build/crispnlp-prepare grc inputs/grc.tsv inputs
for lang in la ar fa; do
    build/crispnlp-prepare "$lang" data/paradigms.tsv inputs
done
for lang in grc he la ar fa; do
    build/crispnlp train "$lang" "inputs/$lang-train.conllu" > "out/$lang.morph"
    wc -l "inputs/$lang-train.conllu" "out/$lang.morph"
    shasum -a 256 "out/$lang.morph"
done
for lang in grc he; do
    build/crispnlp evaluate "$lang" "out/$lang.morph" "inputs/$lang-dev.conllu" | tee "out/$lang.metrics.tsv"
done
