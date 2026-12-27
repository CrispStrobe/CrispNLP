#!/usr/bin/env bash
# Run after train.sh, split.sh and fetch.sh lemma. Keep Wiki-derived models separate.
set -euo pipefail
cd "$(dirname "$0")/.."
prepare=build/crispnlp-prepare
cli=build/crispnlp
for source in parliament wiki; do
    "$prepare" exclude he conllu "inputs/$source.conllu" inputs/he-dev.conllu > "inputs/$source-safe.conllu"
    "$prepare" exclude he conllu "inputs/$source-safe.conllu" inputs/he-train.conllu > "inputs/$source-fit.conllu"
done
cat inputs/he-fit.conllu inputs/parliament-fit.conllu > inputs/he-plus.conllu
cat inputs/he-plus.conllu inputs/wiki-fit.conllu > inputs/he-all.conllu
# The secondary panel must be unchanged after screening against all training passages.
"$prepare" exclude he conllu inputs/wiki-dev.conllu inputs/he-all.conllu > inputs/wiki-screened.conllu
cmp inputs/wiki-dev.conllu inputs/wiki-screened.conllu
for spec in grc-fit he-fit he-plus he-all; do
    "$cli" train-lemma "${spec%%-*}" "inputs/$spec.conllu" > "out/$spec.lemma"
    shasum -a 256 "out/$spec.lemma"
done
"$cli" train-split he inputs/he-all.conllu > out/he.extended.morph
shasum -a 256 out/he.extended.morph

measure_lemmas() {
    local report=$1 lang=$2 split=$3 lexicon=$4 dev=$5
    shift 5
    "$cli" audit-lemma "$lang" "inputs/$lang.gguf" "out/$split.morph" "out/$lexicon.lemma" \
        "inputs/$dev.conllu" "$@" | tee "out/$report.metrics.tsv"
}
measure_lemmas grc.rank grc grc.split grc-fit grc-dev
measure_lemmas grc.pack grc grc.split grc-fit grc-dev inputs/grc.folio
for spec in he-fit he-plus he-all; do
    measure_lemmas "$spec.rank" he he.split "$spec" he-dev
done
measure_lemmas he.wiki he he.split he-all wiki-screened
measure_lemmas he.extended he he.extended he-all he-dev
measure_lemmas he.wiki-extended he he.extended he-all wiki-screened
