#!/usr/bin/env bash
# Requires the corresponding fixed POS, morphology and lemma fits.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/context
case ${1:-} in
    greek-hebrew) panels=(grc he) ;;
    latin-persian) panels=(la_llct fa_seraji fa_perdt) ;;
    quranmorph) panels=(ar_qm); dest=out/local ;;
    *) echo "usage: $0 greek-hebrew|latin-persian|quranmorph" >&2; exit 1 ;;
esac
mkdir -p "$dest"
cli=build/crispnlp
reports=validation/context
for id in "${panels[@]}"; do
    lang=${id%%_*}
    modes=(surface agree)
    model="out/extra/$id"
    fit="inputs/ud/$id-fit.conllu"
    dev="inputs/ud/$id-ud-dev.conllu"
    pack=()
    case $id in
        grc)
            modes+=(wide)
            fit=inputs/grc-fit.conllu
            dev=inputs/grc-dev.conllu
            pack=(inputs/grc.folio)
            layers=(out/grc.split.morph out/grc-fit.lemma out/grc-fit.pos) ;;
        he)
            modes+=(wide)
            fit=inputs/he-all.conllu
            dev=inputs/he-dev.conllu
            layers=(out/he.extended.morph out/he-all.lemma out/he-all.pos) ;;
        *)
            if [[ $id == la_llct ]]; then modes+=(wide); fi
            if [[ $id == ar_qm ]]; then model=out/local/ar_qm; fi
            layers=("$model.morph" "$model.lemma" "$model.pos") ;;
    esac
    modes+=(compact)
    models=()
    for mode in "${modes[@]}"; do
        options=()
        stem=$dest/$id
        if [[ $mode == agree ]]; then options=(--agreement); stem+=.agree; fi
        if [[ $mode == wide ]]; then options=(--wide); stem+=.wide; fi
        if [[ $mode == compact ]]; then options=(--compact); stem+=.compact; fi
        "$cli" train-context "$lang" "$fit" "${options[@]}" > "$stem.ctx"
        models+=("$stem.ctx")
        audit=("$cli" audit-context "$lang" "inputs/$lang.gguf" "${layers[@]}" "$stem.ctx")
        "${audit[@]}" "$dev" "${pack[@]}" > "$stem.tsv"
        cmp "$reports/${stem##*/}.tsv" "$stem.tsv"
        head -12 "$stem.tsv"
        if [[ $lang == he ]]; then
            "${audit[@]}" inputs/wiki-dev.conllu > "$stem.wiki.tsv"
            cmp "$reports/${stem##*/}.wiki.tsv" "$stem.wiki.tsv"
        fi
    done
    if [[ $id != ar_qm ]]; then
        shasum -a 256 "${models[@]}" > "$dest/$id.sha256"
        grep -F "  $dest/$id." "$reports/SHA256SUMS" | cmp - "$dest/$id.sha256"
    fi
    # Compare complete JSON documents. Only morphology may change.
    sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
    args=("$cli" analyze "$lang" --model "inputs/$lang.gguf" --morph "${layers[0]}" --lemma-model "${layers[1]}" --pos-model "${layers[2]}")
    if [[ $id == grc ]]; then args+=(--inflections inputs/grc.folio); fi
    "${args[@]}" "$sample" > "$stem.before"
    CRISPNLP_CONTEXT=0 "${args[@]}" --context-model "$stem.ctx" "$sample" > "$stem.off"
    cmp "$stem.before" "$stem.off"
    "${args[@]}" --context-model "$stem.ctx" "$sample" > "$stem.on"
    jq -e --slurpfile ref "$stem.before" 'del(.readings[].feats)==($ref[0]|del(.readings[].feats))' "$stem.on"
done
