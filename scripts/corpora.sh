#!/usr/bin/env bash
# Requires the base GGUFs, train.sh and fetch.sh corpora.
set -euo pipefail
cd "$(dirname "$0")/.."
prepare=build/crispnlp-prepare
cli=build/crispnlp
fit_panel() {
    local id=$1 lang=${1%%_*} stem="$2/$1" src=inputs/ud/$1
    local fit=$src-fit.conllu dev=$src-ud-dev.conllu
    local reserved=$dev
    if [[ $lang == fa ]]; then reserved=inputs/ud/fa-reserved.conllu; fi
    "$prepare" exclude "$lang" conllu "$src-ud-train.conllu" "$reserved" > "$fit"
    "$cli" train-split "$lang" "$fit" > "$stem.morph"
    if [[ $id == ar_ara ]]; then
        "$cli" train-lemma "$lang" "$fit" --unpointed > "$stem.lemma"
    else
        "$cli" train-lemma "$lang" "$fit" > "$stem.lemma"
    fi
    "$cli" train-pos "$lang" "$fit" > "$stem.pos"
    "$cli" audit "$lang" "inputs/$lang.gguf" "out/$lang.morph" "$dev" > "$stem.base.tsv"
    "$cli" audit-lemma "$lang" "inputs/$lang.gguf" "$stem.morph" "$stem.lemma" "$dev" > "$stem.tsv"
    "$cli" audit-pos "$lang" "inputs/$lang.gguf" "$stem.morph" "$stem.lemma" "$stem.pos" "$dev" | tee "$stem.pos.tsv"
}

if [[ ${1:-} == quranmorph ]]; then
    # Keep local research outputs outside every upload path.
    mkdir -p out/local
    "$prepare" quranmorph inputs/ud/qm.csv inputs/ud
    fit_panel ar_qm out/local
    exit 0
fi
[[ $# == 0 ]] || { echo "usage: $0 [quranmorph]" >&2; exit 1; }
mkdir -p out/extra
"$prepare" unimorph inputs/ud/ara inputs/ud
cat inputs/ud/fa_{perdt,seraji}-ud-dev.conllu > inputs/ud/fa-reserved.conllu
for id in la_llct fa_seraji fa_perdt ar_ara; do
    fit_panel "$id" out/extra
done
for id in fa_seraji fa_perdt; do
    other=fa_seraji
    if [[ $id == fa_seraji ]]; then other=fa_perdt; fi
    stem=out/extra/$id
    build/crispnlp audit-pos fa inputs/fa.gguf "$stem.morph" "$stem.lemma" "$stem.pos" \
        "inputs/ud/$other-ud-dev.conllu" > "$stem.on-$other.tsv"
done
shasum -a 256 out/extra/{la_llct,fa_seraji,fa_perdt,ar_ara}.{morph,lemma,pos} > out/extra/SHA256SUMS
