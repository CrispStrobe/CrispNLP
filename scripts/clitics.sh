#!/usr/bin/env bash
# Hebrew uses the screened Wiki + Knesset fit. PADT stays outside archives.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/clitics
cli=build/crispnlp
case ${1:-} in
    he)
        fit=inputs/he-all.conllu
        checks=validation/joint/SHA256SUMS
        panels=(he wiki) ;;
    ar)
        fit=inputs/ud/ar_padt-fit.conllu
        checks=validation/padt/SHA256SUMS
        dest=out/local
        build/crispnlp-prepare exclude ar conllu inputs/ud/ar_padt-ud-train.conllu inputs/ud/ar_padt-ud-dev.conllu > "$fit"
        panels=(ar_padt) ;;
    *) echo "usage: $0 he|ar" >&2; exit 1 ;;
esac
lang=$1
mkdir -p "$dest"
model=$dest/$lang.clitics
gguf=inputs/$lang.gguf
awk -v path="$fit" '$2==path {print; n++} END {if(n!=1) exit 1}' "$checks" | shasum -a 256 -c -
"$cli" train-clitics "$lang" "$fit" > "$model"
shasum -a 256 "$model" > "$dest/$lang.clitics.sha256"
for panel in "${panels[@]}"; do
    dev=inputs/$panel-dev.conllu
    if [[ $lang == ar ]]; then dev=inputs/ud/ar_padt-ud-dev.conllu; fi
    "$cli" audit-clitics "$lang" "$gguf" "$model" "$dev" > "$dest/$panel.clitics.tsv"
    cat "$dest/$panel.clitics.tsv"
done
sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
base=("$cli" analyze "$lang" --model "$gguf")
"${base[@]}" "$sample" > "$dest/$lang.clitics.base"
CRISPNLP_CLITICS=0 "${base[@]}" --clitic-model "$model" "$sample" | cmp "$dest/$lang.clitics.base" -
"${base[@]}" --clitic-model "$model" "$sample" |
    jq -e --slurpfile ref "$dest/$lang.clitics.base" 'del(.words)==$ref[0] and (.words|length)>0'
