#!/usr/bin/env bash
# Optional Arabic news experiment. Keep learned parameters out of all archives.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/local
mkdir -p "$dest"
cli=build/crispnlp
stem=$dest/ar_padt
src=inputs/ud/ar_padt
fit=$src-fit.conllu
dev=$src-ud-dev.conllu
reports=validation/padt
awk '$2 ~ /^inputs\/ud\/ar_padt-ud-/ {print; n++} END {if(n!=2) exit 1}' "$reports/SHA256SUMS" | shasum -a 256 -c -
build/crispnlp-prepare exclude ar conllu "$src-ud-train.conllu" "$dev" > "$fit"
# Count omitted components independently of the surface-word scorer.
awk -F '\t' '
    $1~/^[0-9]+-[0-9]+$/ {m++; split($1,a,"-"); c+=a[2]-a[1]+1}
    $1~/^[0-9]+$/ {s++}
    END { print "UD words, ranges, components",s,m,c }
' "$dev"
"$cli" train-split ar "$fit" > "$stem.morph"
"$cli" train-lemma ar "$fit" > "$stem.lemma"
"$cli" train-pos ar "$fit" > "$stem.pos"
"$cli" train-joint ar "$fit" > "$stem.joint"
pipeline=(ar inputs/ar.gguf "$stem.morph" "$stem.lemma" "$stem.pos")
"$cli" audit-pos "${pipeline[@]}" "$dev" > "$stem.pos.tsv"
"$cli" audit-joint "${pipeline[@]}" "$stem.joint" "$dev" > "$stem.joint.tsv"
"$cli" audit-joint "${pipeline[@]}" "$stem.joint" "$dev" --joint-retag > "$stem.retag.tsv"
scripts/paradigm.sh ar_padt

# Hold the joint and feature models fixed. Cross the two lemma
# proposals with either the fitted POS layer or the pinned GGUF tags.
"$cli" train-lemma ar "$fit" --vocalized > "$stem.vocalized.lemma"
for mode in native vocalized native-vocalized; do
    lemma=$stem.lemma
    if [[ $mode == *vocalized ]]; then lemma=$stem.vocalized.lemma; fi
    pos=1
    if [[ $mode == native* ]]; then pos=0; fi
    CRISPNLP_POS=$pos "$cli" audit-joint ar inputs/ar.gguf "$stem.morph" "$lemma" "$stem.pos" \
        "$stem.joint" "$dev" --paradigm-model "$stem.paradigm" --paradigm-all > "$stem.$mode.tsv"
done
shasum -a 256 -c "$reports/SHA256SUMS"
for report in "$reports"/*.tsv; do cmp "$report" "$dest/${report##*/}"; done
