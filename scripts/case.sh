#!/usr/bin/env bash
# Arabic PADT research only. Run after scripts/words.sh ar.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/local
model=$dest/ar.case
fit=inputs/ud/ar_padt-fit.conllu
dev=inputs/ud/ar_padt-ud-dev.conllu
screened=$dest/ar_padt.screened.conllu
checks=validation/peer
awk '$2 ~ /^inputs\/ud\// {print}' validation/padt/SHA256SUMS | shasum -a 256 -c -
shasum -a 256 -c validation/clitics/ar.clitics.sha256 validation/words/ar.words.sha256
build/crispnlp-prepare exclude ar conllu "$dev" inputs/ud/ar_padt-ud-train.conllu > "$screened"
awk -v path="$screened" '$2=="inputs/peer/ar_padt.ar_padt.screened.conllu" {print $1"  "path}' \
    "$checks/screen.sha256" | shasum -a 256 -c -
build/crispnlp train-case ar "$fit" > "$model"
shasum -a 256 -c "$checks/case.sha256"
for panel in full screened; do
    input=$dev
    if [[ $panel == screened ]]; then input=$screened; fi
    name=ar_padt.$panel.case.tsv
    build/crispnlp audit-words ar inputs/ar.gguf "$dest/ar.clitics" "$dest/ar.words" "$input" \
        --case-model "$model" > "$dest/$name"
    cmp "$checks/$name" "$dest/$name"
    awk -F '\t' '$1 ~ /_(forms|pos|lemma)$/ && ($7 || $8) {exit 1}' "$dest/$name"
    grep -E '^all_(joint|case)[[:space:]]' "$dest/$name"
done
