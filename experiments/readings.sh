#!/usr/bin/env bash
# From a prepared CrispNLP checkout. Keep PADT weights and data private.
set -euo pipefail
results=$1
mkdir -p "$results"
python "$(dirname "$0")/candidates.py" inputs
build/crispnlp-prepare grc inputs/grc.tsv inputs
for lang in ar grc; do
    if [[ $lang == ar ]]; then
        source=inputs/ud/ar_padt-ud
        extra=(--vocalized)
    else
        source=inputs/grc
        extra=()
    fi
    fit=inputs/$lang-sentence-fit.conllu
    dev=$source-dev.conllu
    build/crispnlp-prepare exclude "$lang" conllu "$source-train.conllu" "$dev" > "$fit"
    build/crispnlp train-split "$lang" "$fit" > "inputs/$lang.morph"
    build/crispnlp train-lemma "$lang" "$fit" "${extra[@]}" > "inputs/$lang.lemma"
    args=(audit-lemma "$lang" "inputs/$lang.gguf" "inputs/$lang.morph" "inputs/$lang.lemma" "$dev")
    build/crispnlp "${args[@]}" > "$results/$lang.baseline.tsv"
    build/crispnlp "${args[@]}" "inputs/$lang.extra.folio" > "$results/$lang.extra.tsv"
    build/crispnlp "${args[@]}" "inputs/$lang.folio" > "$results/$lang.folio.tsv"
    build/crispnlp "${args[@]}" "inputs/$lang.folio" "inputs/$lang.extra.folio" > "$results/$lang.layered.tsv"
done
