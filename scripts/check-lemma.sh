#!/usr/bin/env bash
# Repeat after training to detect a changed data split, prediction or artifact.
set -euo pipefail
cd "$(dirname "$0")/.."
for task in grc.rank grc.pack he-fit.rank he-plus.rank he-all.rank he.wiki he.extended he.wiki-extended; do
    cmp "validation/lemma/$task.metrics.tsv" "out/$task.metrics.tsv"
done
grep '^.*  out/' validation/lemma/SHA256SUMS | shasum -a 256 -c -
for lang in grc he; do
    if [[ $lang = grc ]]; then
        model=out/grc-fit.lemma
    else
        model=out/he-all.lemma
    fi
    args=(build/crispnlp analyze "$lang" --model "inputs/$lang.gguf" --morph "out/$lang.split.morph" --lines)
    head -n 8 "out/$lang.surfaces.jsonl" | jq -r 'join(" ")' > "out/$lang.smoke.txt"
    "${args[@]}" < "out/$lang.smoke.txt" > "out/$lang.before.jsonl"
    CRISPNLP_LEMMA=0 "${args[@]}" --lemma-model "$model" < "out/$lang.smoke.txt" > "out/$lang.off.jsonl"
    cmp "out/$lang.before.jsonl" "out/$lang.off.jsonl"
    "${args[@]}" --lemma-model "$model" < "out/$lang.smoke.txt" > "out/$lang.on.jsonl"
    jq -es --slurpfile prior "out/$lang.before.jsonl" '
      length==8 and any(.[].readings[]; .source|startswith("lemma-")) and
      (. as $now | all(range(0;length);
        . as $i | $now[$i].native == $prior[$i].native and
        ($now[$i].readings | map(.feats)) == ($prior[$i].readings | map(.feats)) and
        all(range(0;($now[$i].readings|length)); . as $j |
          ($prior[$i].readings[$j].source != "split-form" or
           $now[$i].readings[$j] == $prior[$i].readings[$j]))))' "out/$lang.on.jsonl"
done
