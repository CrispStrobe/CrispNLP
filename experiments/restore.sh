#!/usr/bin/env bash
# From the project root, after native_words.sh. All derived files stay in the fit directory.
set -euo pipefail
out=$1
binary=$2
for spec in ar:ud/ar_padt-ud he:he fa:ud/fa_seraji-ud la:ud/la_llct-ud grc:grc; do
    lang=${spec%:*}
    data=inputs/${spec#*:}
    python "$(dirname "$0")/restore.py" "$out/$lang" "$data-train.conllu" "$data-dev.conllu" "$binary"
done
