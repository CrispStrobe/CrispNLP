#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
while IFS=$'\t' read -r lang sample; do
    options=(--model "inputs/$lang.gguf" --morph "out/$lang.morph" --entities data/entities.tsv)
    if [[ $lang != he ]]; then options+=(--inflections "inputs/$lang.folio"); fi
    printf '%s\n%s\n' "$sample $sample" "$sample" |
        build/crispnlp analyze "$lang" "${options[@]}" --lines > "out/$lang.jsonl"
    jq -es --slurpfile ref "out/$lang.reference" '
      length==2 and .[0].native==$ref[0] and
      (.[0].native.tokens|length)==2*(.[1].native.tokens|length) and
      all(.[]; (.native.tokens|length)==(.readings|length))' "out/$lang.jsonl"
    jq -c '[.native.tokens[].text], [.readings[] | [.lemma,.feats,.source]], .entities' "out/$lang.jsonl" | tail -3
done < data/samples.tsv
for lang in grc he; do
    build/crispnlp evaluate-pipeline "$lang" "inputs/$lang.gguf" "out/$lang.morph" \
      "inputs/$lang-dev.conllu" | tee "out/$lang.pipeline.metrics.tsv"
done
