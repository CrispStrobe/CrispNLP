#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
cmp validation/corpora/SHA256SUMS out/extra/SHA256SUMS
shasum -a 256 -c validation/corpora/SHA256SUMS
for id in la_llct fa_seraji fa_perdt ar_ara; do
    for report in "$id.base" "$id" "$id.pos"; do
        cmp "validation/corpora/$report.tsv" "out/extra/$report.tsv"
    done
    lang=${id%%_*}
    sample=$(awk -F '\t' -v lang="$lang" '$1 == lang { print $2 }' data/samples.tsv)
    stem=out/extra/$id
    args=(build/crispnlp analyze "$lang" --model "inputs/$lang.gguf" --morph "$stem.morph" --lemma-model "$stem.lemma")
    "${args[@]}" "$sample" > "$stem.before"
    CRISPNLP_POS=0 "${args[@]}" --pos-model "$stem.pos" "$sample" > "$stem.off"
    cmp "$stem.before" "$stem.off"
    "${args[@]}" --pos-model "$stem.pos" "$sample" > "$stem.on"
    jq -e --slurpfile ref "$stem.before" '
      .native == $ref[0].native and (.readings | length > 0) and
      all(.readings[]; .upos | type == "string" and length > 0)' "$stem.on"
done
for report in fa_seraji.on-fa_perdt fa_perdt.on-fa_seraji; do
    cmp "validation/corpora/$report.tsv" "out/extra/$report.tsv"
done
