#!/usr/bin/env bash
# From the same CrispNLP root as words.sh, supply the fit directory and reference executable.
set -euo pipefail
out=$1
binary=$2
for spec in la:ud/la_llct-ud fa:ud/fa_seraji-ud he:he ar:ud/ar_padt-ud grc:grc; do
    lang=${spec%:*}
    extra=()
    if [[ $lang == he ]]; then extra=(--biose inputs/he-dev.biose); fi
    python "$(dirname "$0")/export_words.py" "$out/$lang" "inputs/${spec#*:}-dev.conllu" "$binary" "${extra[@]}"
done
