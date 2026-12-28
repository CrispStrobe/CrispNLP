#!/usr/bin/env bash
# Run after scripts/joint.sh greek-hebrew.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 ]]; then
    echo "usage: $0 grc|he" >&2
    exit 1
fi

lang=$1
case $lang in
    grc)
        fit=inputs/grc-fit.conllu
        layers=(out/grc.split.morph out/grc-fit.lemma out/grc-fit.pos)
        args=(--context-model out/context/grc.agree.ctx --inflections inputs/grc.folio) ;;
    he)
        fit=inputs/he-all.conllu
        layers=(out/he.extended.morph out/he-all.lemma out/he-all.pos)
        args=(--context-model out/context/he.ctx) ;;
    *)
        echo "usage: $0 grc|he" >&2
        exit 1 ;;
esac
cli=build/crispnlp
reports=validation/joint
dest=out/paradigm
gguf=inputs/$lang.gguf
joint=out/joint/$lang.joint
model=$dest/$lang.paradigm
mkdir -p "$dest"

awk -v path="$fit" '$2==path { print; n++ } END { if (n!=1) exit 1 }' \
    "$reports/SHA256SUMS" | shasum -a 256 -c -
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
        "$cli" audit-joint "$lang" "$gguf" "${layers[@]}" "$joint" "$dev" \
            "${args[@]}" "$@" --paradigm-model "$model" ${scope[@]+"${scope[@]}"} > "$output"
        # Require the paired audit to reproduce the panel's original joint fit.
        awk -F '\t' '
            FILENAME==ARGV[1] { targets[$1]=$2; correct[$1]=$3; next }
            $1 ~ /^(aligned|upos|coverage|lemma|lemma_with_identity|features|joint|upos_on_marked|upos_lemma_on_marked|unmarked|joint_including_unmarked)$/ {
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
                if (bad || n!=11) exit 1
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
        --lemma-model "${layers[1]}" --pos-model "${layers[2]}" --joint-model "$joint"
        "${args[@]}" "$@")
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

audit_panel "$lang" "inputs/$lang-dev.conllu" "$lang.retag" --joint-retag
if [[ $lang == he ]]; then
    audit_panel he.wiki inputs/wiki-dev.conllu he.on-wiki
fi
