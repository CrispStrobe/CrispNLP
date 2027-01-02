#!/usr/bin/env bash
# Run from the CrispNLP root with prepared inputs. Forward sizing arguments to every fit.
set -euo pipefail
out=$1
shift
build/crispnlp-prepare grc inputs/grc.tsv inputs
for spec in la:ud/la_llct-ud fa:ud/fa_seraji-ud he:he ar:ud/ar_padt-ud grc:grc; do
    lang=${spec%:*}
    f=inputs/${spec#*:}
    extra=()
    if [[ $lang == he ]]; then
        extra=(--biose inputs/he-train.biose inputs/he-dev.biose)
    fi
    python "$(dirname "$0")/train_words.py" "$lang" "$f-train.conllu" "$f-dev.conllu" "$out/$lang" "${extra[@]}" "$@"
done
