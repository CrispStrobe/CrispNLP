#!/usr/bin/env bash
# Compare every held-out fit with the published, source-matched panels.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/selector
reports=validation/selector
shasum -a 256 -c "$reports/SHA256SUMS"
for expected in "$reports"/*.tsv; do
    cmp "$expected" "$dest/${expected##*/}"
done
# Exercise the packaged files with real GGUFs. Selector rollback restores
# full joint replacement. Joint rollback restores the pre-joint analysis.
for id in la_llct fa_seraji fa_perdt; do
    lang=${id%%_*}
    sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
    stem=out/extra/$id
    base=(build/crispnlp analyze "$lang" --model "inputs/$lang.gguf" --pos-model "$stem.pos"
          --morph "$stem.morph" --lemma-model "$stem.lemma")
    if [[ $lang == la ]]; then base+=(--context-model out/context/la_llct.wide.ctx); fi
    joint=(--joint-model "out/joint/$id.joint")
    "${base[@]}" "$sample" > "$dest/$id.base"
    "${base[@]}" "${joint[@]}" "$sample" > "$dest/$id.full"
    for variant in '' .rank; do
        run=("${base[@]}" "${joint[@]}" --selector-model "$dest/$id$variant.sel" "$sample")
        CRISPNLP_SELECTOR=0 "${run[@]}" | cmp "$dest/$id.full" -
        CRISPNLP_JOINT=0 "${run[@]}" | cmp "$dest/$id.base" -
        "${run[@]}" | jq -e --slurpfile ref "$dest/$id.base" '
          .native==$ref[0].native and .entities==$ref[0].entities and
          ([.readings[].candidates]==[$ref[0].readings[].candidates])'
    done
done
