#!/usr/bin/env bash
# Run after the fixed upstream fits. Never rewrite a shared split.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=out/joint
case ${1:-} in
    greek-hebrew) panels=(grc he) ;;
    latin-persian) panels=(la_llct fa_seraji fa_perdt) ;;
    quranmorph) panels=(ar_qm); dest=out/local ;;
    *) echo "usage: $0 greek-hebrew|latin-persian|quranmorph" >&2; exit 1 ;;
esac
mkdir -p "$dest"
cli=build/crispnlp
reports=validation/joint
audit_readings() {
    local dev=$1 prior=$2 name=$3
    shift 3
    local output=$dest/$name.tsv
    "$cli" audit-joint "$lang" "inputs/$lang.gguf" "${layers[@]}" "$model" "$dev" "${args[@]}" "$@" > "$output"
    # Check that the prior column actually reproduces the published pipeline.
    awk -F '\t' '
        NR==FNR { targets[$1]=$2; correct[$1]=$3; next }
        $1 ~ /^(aligned|upos|lemma|features|joint)$/ {
            if ($2!=targets[$1] || $5!=correct[$1]) exit 1
            n++
        }
        $1=="joint" { total=$2; now=$3; old=$5 }
        /^path_/ { t+=$2; a+=$3; b+=$5 }
        END { if (n!=5 || t!=total || a!=now || b!=old) exit 1 }
    ' "$prior" "$output"
    cmp "$reports/$name.tsv" "$output"
    echo "$name"
    head -8 "$output"
}
for id in "${panels[@]}"; do
    lang=${id%%_*}
    base="out/extra/$id"
    fit="inputs/ud/$id-fit.conllu"
    dev="inputs/ud/$id-ud-dev.conllu"
    prior="validation/corpora/$id.pos.tsv"
    args=()
    other=
    case $id in
        grc)
            fit=inputs/grc-fit.conllu
            dev=inputs/grc-dev.conllu
            prior=validation/context/grc.agree.tsv
            args=(--context-model out/context/grc.agree.ctx --inflections inputs/grc.folio)
            layers=(out/grc.split.morph out/grc-fit.lemma out/grc-fit.pos) ;;
        he)
            fit=inputs/he-all.conllu
            dev=inputs/he-dev.conllu
            prior=validation/context/he.tsv
            other=wiki
            args=(--context-model out/context/he.ctx)
            layers=(out/he.extended.morph out/he-all.lemma out/he-all.pos) ;;
        *)
            if [[ $id == la_llct ]]; then
                args=(--context-model out/context/la_llct.wide.ctx)
                prior=validation/context/la_llct.wide.tsv
            fi
            if [[ $id == ar_qm ]]; then base=out/local/ar_qm; fi
            if [[ $id == fa_seraji ]]; then other=fa_perdt; fi
            if [[ $id == fa_perdt ]]; then other=fa_seraji; fi
            layers=("$base.morph" "$base.lemma" "$base.pos") ;;
    esac
    if [[ $id != ar_qm ]]; then
        grep -F "  $fit" "$reports/SHA256SUMS" | shasum -a 256 -c -
    fi
    for mode in lexical retag suffix; do
        options=()
        name=$id
        if [[ $mode == retag ]]; then
            name+=.retag
            model="$dest/$id.joint"
            options=(--joint-retag)
        else
            trainer=()
            if [[ $mode == suffix ]]; then name+=.suffix; trainer=(--suffixes); fi
            model="$dest/$name.joint"
            "$cli" train-joint "$lang" "$fit" "${trainer[@]}" > "$model"
            if [[ $id != ar_qm ]]; then
                grep -F "  $model" "$reports/SHA256SUMS" | shasum -a 256 -c -
            fi
        fi
        audit_readings "$dev" "$prior" "$name" "${options[@]}"
        if [[ $other == wiki ]]; then
            audit_readings inputs/wiki-dev.conllu validation/context/he.wiki.tsv "$name.on-wiki" "${options[@]}"
        elif [[ -n $other ]]; then
            audit_readings "inputs/ud/$other-ud-dev.conllu" "validation/corpora/$id.on-$other.tsv" "$name.on-$other" "${options[@]}"
        fi
    done
    sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
    analyze=("$cli" analyze "$lang" --model "inputs/$lang.gguf" --morph "${layers[0]}" --lemma-model "${layers[1]}" --pos-model "${layers[2]}" "${args[@]}")
    "${analyze[@]}" "$sample" > "$dest/$id.before"
    CRISPNLP_JOINT=0 "${analyze[@]}" --joint-model "$dest/$id.joint" "$sample" > "$dest/$id.off"
    cmp "$dest/$id.before" "$dest/$id.off"
    "${analyze[@]}" --joint-model "$dest/$id.joint" "$sample" > "$dest/$id.on"
    jq -e --slurpfile ref "$dest/$id.before" '
      .native==$ref[0].native and .entities==$ref[0].entities and
      ([.readings[].candidates]==[$ref[0].readings[].candidates])' "$dest/$id.on"
done
