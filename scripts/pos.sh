#!/usr/bin/env bash
# Requires the Greek and Hebrew split, lemma and inflection recipes.
set -euo pipefail
cd "$(dirname "$0")/.."
for lang in grc he; do
    stem=out/$lang-fit
    build/crispnlp train-pos "$lang" "inputs/$lang-fit.conllu" > "$stem.pos"
    build/crispnlp audit-pos "$lang" "inputs/$lang.gguf" "out/$lang.split.morph" "$stem.lemma" "$stem.pos" "inputs/$lang-dev.conllu" > "$stem.pos.tsv"
    head -8 "$stem.pos.tsv"
done
build/crispnlp train-pos he inputs/he-all.conllu > out/he-all.pos
for panel in he wiki; do
    build/crispnlp audit-pos he inputs/he.gguf out/he.extended.morph out/he-all.lemma out/he-all.pos "inputs/$panel-dev.conllu" > "out/he-all.$panel.pos.tsv"
    head -8 "out/he-all.$panel.pos.tsv"
done
build/crispnlp audit-pos grc inputs/grc.gguf out/grc.split.morph out/grc-fit.lemma out/grc-fit.pos \
    inputs/grc-dev.conllu inputs/grc.folio > out/grc-fit.pack.pos.tsv
shasum -a 256 out/{grc-fit,he-fit,he-all}.pos > out/pos.sha256
cmp validation/corpora/pos.sha256 out/pos.sha256
for report in grc-fit grc-fit.pack he-fit he-all.he he-all.wiki; do
    cmp "validation/corpora/$report.pos.tsv" "out/$report.pos.tsv"
done
