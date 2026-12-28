#!/usr/bin/env bash
# Requires the fitted pipeline for the requested source.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() {
    echo "usage: $0 grc|he|ar_ara|ar_padt|la_llct|fa_seraji|fa_perdt" >&2
    exit 1
}
[[ $# == 1 ]] || usage
id=$1
lang=${id%%_*}
cli=build/crispnlp
reports=validation/joint
checks=$reports/SHA256SUMS
dest=out/paradigm
gguf=inputs/$lang.gguf
joint=out/joint/$id.joint
fit=inputs/ud/$id-fit.conllu
dev=inputs/ud/$id-ud-dev.conllu
prior=$id.retag
args=()
base=out/extra/$id
case $id in
    grc)
        fit=inputs/grc-fit.conllu
        dev=inputs/grc-dev.conllu
        layers=(out/grc.split.morph out/grc-fit.lemma out/grc-fit.pos)
        args=(--context-model out/context/grc.agree.ctx --inflections inputs/grc.folio) ;;
    he)
        fit=inputs/he-all.conllu
        dev=inputs/he-dev.conllu
        layers=(out/he.extended.morph out/he-all.lemma out/he-all.pos)
        args=(--context-model out/context/he.ctx) ;;
    la_llct|fa_seraji|fa_perdt|ar_ara|ar_padt)
        case $id in
            la_llct) args=(--context-model out/context/la_llct.wide.ctx) ;;
            fa_seraji)
                args=(--selector-model out/selector/fa_seraji.sel)
                reports=validation/selector
                prior=$id ;;
            ar_ara|ar_padt)
                joint=
                prior=$id.pos
                reports=validation/corpora
                checks=validation/inflections/SHA256SUMS
                if [[ $id == ar_padt ]]; then
                    dest=out/local
                    base=$dest/$id
                    reports=validation/padt
                    checks=$reports/SHA256SUMS
                fi ;;
        esac
        layers=("$base.morph" "$base.lemma" "$base.pos") ;;
    *) usage ;;
esac
model=$dest/$id.paradigm
mkdir -p "$dest"

awk -v path="$fit" '$2==path { print; n++ } END { if (n!=1) exit 1 }' \
    "$checks" | shasum -a 256 -c -
"$cli" train-paradigm "$lang" "$fit" > "$model"

audit_panel() {
    local name=$1 dev=$2 prior=$3
    shift 3
    local suffix output
    local -a scope
    for suffix in '' .all; do
        scope=()
        if [[ $suffix == .all ]]; then scope=(--paradigm-all); fi
        output=$dest/$name$suffix.tsv
        if [[ -z $joint ]]; then
            "$cli" audit-paradigm "$lang" "$gguf" "${layers[@]}" "$model" "$dev" \
                ${scope[@]+"${scope[@]}"} > "$output"
        else
            "$cli" audit-joint "$lang" "$gguf" "${layers[@]}" "$joint" "$dev" \
                ${args[@]+"${args[@]}"} "$@" --paradigm-model "$model" ${scope[@]+"${scope[@]}"} > "$output"
        fi
        # Require the paired audit to reproduce the panel's original joint fit.
        awk -F '\t' -v joint_model="$joint" '
            FILENAME==ARGV[1] { targets[$1]=$2; correct[$1]=$3; next }
            $1 ~ /^(aligned|upos|coverage|lemma|lemma_with_identity|features|joint|upos_on_marked|upos_lemma_on_marked|unmarked|joint_including_unmarked)$/ {
                # Standalone POS audits have no marked-only or unmarked rows.
                if (!joint_model && $1 ~ /^(upos_on_marked|upos_lemma_on_marked|unmarked|joint_including_unmarked)$/) next
                if (++seen[$1]!=1 || $2!=targets[$1] || $5!=correct[$1]) {
                    print "baseline mismatch at " $1 " in " FILENAME > "/dev/stderr"
                    bad=1
                }
                n++
            }
            $1 ~ /^(aligned|upos|coverage|lemma|lemma_with_identity|upos_on_marked|upos_lemma_on_marked)$/ {
                if ($3!=$5 || $7!=0 || $8!=0) {
                    print "unexpected alignment, tag or lemma change at " $1 " in " FILENAME > "/dev/stderr"
                    bad=1
                }
            }
            $1=="joint" {
                for (i=2; i<=9; i++) joint[i]=$i
            }
            /^path_/ {
                for (i=2; i<=9; i++) if (i!=4) paths[i]+=$i
            }
            END {
                if (bad || n!=(joint_model ? 11 : 7)) exit 1
                for (i=2; i<=9; i++) if (i!=4 && paths[i]!=joint[i]) {
                    print "path counts do not sum to joint counts in " FILENAME > "/dev/stderr"
                    exit 1
                }
            }
        ' "$reports/$prior.tsv" "$output"
        echo "$output"
        head -8 "$output"
    done

    # Both modes should produce the same results on unseen spellings.
    cmp <(grep $'^path_unseen\t' "$dest/$name.tsv") <(grep $'^path_unseen\t' "$dest/$name.all.tsv")
    local sample
    sample=$(awk -F '\t' -v lang="$lang" '$1==lang {print $2}' data/samples.tsv)
    local -a analyze
    analyze=("$cli" analyze "$lang" --model "$gguf" --morph "${layers[0]}"
        --lemma-model "${layers[1]}" --pos-model "${layers[2]}")
    if [[ -n $joint ]]; then
        analyze+=(--joint-model "$joint" ${args[@]+"${args[@]}"} "$@")
    fi
    "${analyze[@]}" "$sample" > "$dest/$name.before"
    CRISPNLP_PARADIGM=0 "${analyze[@]}" --paradigm-model "$model" "$sample" > "$dest/$name.off"
    cmp "$dest/$name.before" "$dest/$name.off"
    for suffix in '' .all; do
        scope=()
        if [[ $suffix == .all ]]; then scope=(--paradigm-all); fi
        "${analyze[@]}" --paradigm-model "$model" ${scope[@]+"${scope[@]}"} "$sample" > "$dest/$name$suffix.on"
        jq -e --slurpfile ref "$dest/$name.before" '
          .native==$ref[0].native and .entities==$ref[0].entities and
          ([.readings[] | {upos, lemma, candidates}]==[$ref[0].readings[] | {upos, lemma, candidates}])' \
            "$dest/$name$suffix.on"
    done
}

case $id in
    ar_ara|fa_seraji) audit_panel "$id" "$dev" "$prior" ;;
    ar_padt)
        audit_panel "$id" "$dev" "$prior"
        joint=$dest/$id.joint
        audit_panel "$id.joint.refine" "$dev" "$id.joint" ;;
    *) audit_panel "$id" "$dev" "$prior" --joint-retag ;;
esac
if [[ $id == he ]]; then
    audit_panel he.wiki inputs/wiki-dev.conllu he.on-wiki
fi
