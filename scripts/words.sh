#!/usr/bin/env bash
# Run after clitics.sh for the same language. PADT stays outside archives.
set -euo pipefail
cd "$(dirname "$0")/.."
cli=build/crispnlp
case ${1:-} in
    he)
        fit=inputs/he-all.conllu
        checks=validation/joint/SHA256SUMS
        dest=out/clitics
        panels=(he wiki) ;;
    ar)
        fit=inputs/ud/ar_padt-fit.conllu
        checks=validation/padt/SHA256SUMS
        dest=out/local
        panels=(ar_padt) ;;
    *) echo "usage: $0 he|ar" >&2; exit 1 ;;
esac
lang=$1
model=$dest/$lang.words
clitics=$dest/$lang.clitics
gguf=inputs/$lang.gguf
shasum -a 256 -c "validation/clitics/$lang.clitics.sha256"
awk -v path="$fit" '$2==path {print; n++} END {if(n!=1) exit 1}' "$checks" | shasum -a 256 -c -
"$cli" train-words "$lang" "$fit" > "$model"
shasum -a 256 "$model" > "$dest/$lang.words.sha256"
for panel in "${panels[@]}"; do
    dev=inputs/$panel-dev.conllu
    if [[ $lang == ar ]]; then dev=inputs/ud/ar_padt-ud-dev.conllu; fi
    for mode in full backoff; do
        options=()
        if [[ $mode == backoff ]]; then options+=(--word-backoff); fi
        tsv=$dest/$panel.$mode.words.tsv
        "$cli" audit-words "$lang" "$gguf" "$clitics" "$model" "$dev" "${options[@]}" > "$tsv"
        awk -F '\t' '
          NR==FNR {baseline[$1]=$4; next}
          FNR==1 {next}
          $1 in baseline && baseline[$1]!=$5 {exit 1}
          $3!=$6+$7 || $5!=$6+$8 || $2!=$3+$8+$9 {exit 1}
          $1 ~ /_forms$/ && ($7 || $8) {exit 1}
          $1 ~ /^(single|component|all)_joint$/ {
              split($1,p,"_")
              if($2!=baseline[p[1]"_targets"]) exit 1
              for(i=2;i<=9;i++) if(i!=4) sums[i]+=($1=="all_joint"?1:-1)*$i
              n++
          }
          END {if(n!=3) exit 1; for(i in sums) if(sums[i]) exit 1}
        ' "validation/clitics/$panel.clitics.tsv" "$tsv"
        grep '_joint[[:space:]]' "$tsv"
    done
    cmp <(grep -E '_(lemma|pos|forms)[[:space:]]' "$dest/$panel.full.words.tsv") \
        <(grep -E '_(lemma|pos|forms)[[:space:]]' "$dest/$panel.backoff.words.tsv")
done
sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
base=("$cli" analyze "$lang" --model "$gguf" --clitic-model "$clitics")
"${base[@]}" "$sample" > "$dest/$lang.words.base"
CRISPNLP_WORDS=0 "${base[@]}" --word-model "$model" "$sample" | cmp "$dest/$lang.words.base" -
