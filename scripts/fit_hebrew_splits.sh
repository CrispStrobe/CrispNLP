#!/usr/bin/env bash
# Reproduce the Hebrew fit from train.sh and lemma.sh without fitting other models.
set -euo pipefail
cd "$(dirname "$0")/.."
prepare=build/crispnlp-prepare
mkdir -p out/clitics
"$prepare" exclude he conllu inputs/he-train.conllu inputs/he-dev.conllu > inputs/he-fit.conllu
for source in parliament wiki; do
    "$prepare" exclude he conllu "inputs/$source.conllu" inputs/he-dev.conllu > "inputs/$source-safe.conllu"
    "$prepare" exclude he conllu "inputs/$source-safe.conllu" inputs/he-train.conllu > "inputs/$source-fit.conllu"
done
cat inputs/{he,parliament,wiki}-fit.conllu > inputs/he-all.conllu
"$prepare" exclude he conllu inputs/wiki-dev.conllu inputs/he-all.conllu > inputs/wiki-screened.conllu
cmp inputs/wiki-dev.conllu inputs/wiki-screened.conllu
awk '$2=="inputs/he-all.conllu" {print}' validation/joint/SHA256SUMS | shasum -a 256 -c -
build/crispnlp train-clitics he inputs/he-all.conllu > out/clitics/he.clitics
shasum -a 256 -c validation/clitics/he.clitics.sha256
