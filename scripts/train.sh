#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p out
build/crispnlp-prepare grc inputs/grc.tsv inputs
for lang in la ar fa; do
    build/crispnlp-prepare "$lang" data/paradigms.tsv inputs
done
for lang in grc he la ar fa; do
    corpus="inputs/$lang-train.conllu"
    if [[ $lang == he || $lang == grc ]]; then
        build/crispnlp-prepare exclude "$lang" conllu "$corpus" "inputs/$lang-dev.conllu" > "inputs/$lang-fit.conllu"
        corpus="inputs/$lang-fit.conllu"
    fi
    build/crispnlp train "$lang" "$corpus" > "out/$lang.morph"
    wc -l "$corpus" "out/$lang.morph"
    shasum -a 256 "out/$lang.morph"
done
for lang in grc he; do
    build/crispnlp evaluate "$lang" "out/$lang.morph" "inputs/$lang-dev.conllu" | tee "out/$lang.metrics.tsv"
done
