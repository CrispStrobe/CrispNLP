#!/usr/bin/env bash
# Requires the screened fit and the corresponding full pipeline models.
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    echo "usage: $0 la_llct|fa_perdt|fa_seraji [fit|audit]" >&2
    exit 1
}
[[ $# -ge 1 && $# -le 2 ]] || usage
id=$1
phase=${2:-both}
case $phase in fit|audit|both) ;; *) usage ;; esac

other=
prior_suffix=
case $id in
    la_llct) prior_suffix=.retag ;;
    fa_perdt) prior_suffix=.retag; other=fa_seraji ;;
    fa_seraji) other=fa_perdt ;;
    *) usage ;;
esac
lang=${id%%_*}
cli=build/crispnlp
gguf=inputs/$lang.gguf
fit=inputs/ud/$id-fit.conllu
reports=validation/joint
dest=out/selector
base=out/extra/$id
selector=$dest/$id.sel

awk -v path="$fit" '$2==path { print; n++ } END { if (n!=1) exit 1 }' \
    "$reports/SHA256SUMS" | shasum -a 256 -c -
mkdir -p "$dest/$id"
scratch=$(mktemp -d "$dest/$id/run.XXXXXX")
trap 'rm -rf -- "$scratch"' EXIT

if [[ $phase != audit ]]; then
    build/crispnlp-prepare folds "$lang" "$fit" "$scratch/fold"
    for fold in 0 1; do
        train=$scratch/fold.$fold.conllu
        held_out=$scratch/fold.$((1-fold)).conllu
        layer=$scratch/train.$fold
        "$cli" train-split "$lang" "$train" > "$layer.morph"
        "$cli" train-lemma "$lang" "$train" > "$layer.lemma"
        "$cli" train-pos "$lang" "$train" > "$layer.pos"
        "$cli" train-joint "$lang" "$train" > "$layer.joint"
        collect=("$cli" select-examples "$lang" "$gguf" "$layer.morph" "$layer.lemma" "$layer.pos" "$layer.joint" "$held_out")
        if [[ $id == la_llct ]]; then
            "$cli" train-context "$lang" "$train" --wide > "$layer.ctx"
            collect+=(--context-model "$layer.ctx")
        fi
        "${collect[@]}" > "$scratch/examples.$fold.tsv"
    done
    "$cli" train-selector "$lang" "$scratch/examples.0.tsv" "$scratch/examples.1.tsv" > "$scratch/model.sel"
    "$cli" train-selector "$lang" "$scratch/examples.0.tsv" "$scratch/examples.1.tsv" --rank > "$scratch/ranked.sel"
    mv "$scratch/model.sel" "$selector"
    mv "$scratch/ranked.sel" "$dest/$id.rank.sel"
fi

audit_readings() {
    local panel=$1 transfer=${2:-}
    local output=$id$variant$transfer.tsv
    local reference=$reports/$id$prior_suffix$transfer.tsv
    local audit=("$cli" audit-joint "$lang" "$gguf" "$base.morph" "$base.lemma" "$base.pos"
                 "out/joint/$id.joint" "inputs/ud/$panel-ud-dev.conllu" --selector-model "$dest/$id$variant.sel")
    if [[ $id == la_llct ]]; then audit+=(--context-model out/context/la_llct.wide.ctx); fi
    if [[ $prior_suffix == .retag ]]; then audit+=(--prior-retag); fi
    "${audit[@]}" > "$scratch/$output"

    # Check that the prior column reproduces the selected published fit.
    if ! awk -F '\t' '
        NR==FNR { targets[$1]=$2; correct[$1]=$3; next }
        $1 ~ /^(aligned|upos|coverage|lemma|lemma_with_identity|features|joint)$/ {
            if (++seen[$1]!=1 || $2!=targets[$1] || $5!=correct[$1]) {
                print "mismatched prior:", $1, "expected", correct[$1], "/", targets[$1], "got", $5, "/", $2 > "/dev/stderr"
                bad=1
            }
            n++
        }
        END { if (bad || n!=7) exit 1 }
    ' "$reference" "$scratch/$output"; then
        echo "Selector audit failed to reproduce $reference" >&2
        exit 1
    fi
    mv "$scratch/$output" "$dest/$output"
    echo "$dest/$output"
    head -8 "$dest/$output"
}

if [[ $phase != fit ]]; then
    for variant in '' .rank; do
        audit_readings "$id"
        if [[ -n $other ]]; then audit_readings "$other" ".on-$other"; fi
    done
    context=()
    if [[ $id == la_llct ]]; then context=(--context-model out/context/la_llct.wide.ctx); fi
    "$cli" audit-inventory "$lang" "$gguf" "$base.morph" "$base.lemma" "$base.pos" \
        "out/joint/$id.joint" "inputs/ud/$id-ud-dev.conllu" "${context[@]}" > "$scratch/inventory"
    awk -F '\t' '
        NR==FNR && $1=="joint" { n=$2; both=$6; joint=$7; earlier=$8; next }
        NR!=FNR && $1=="all" { ok=($2==both && $3==earlier && $4==joint && n==$2+$3+$4+$5+$6+$7+$8) }
        END { if (!ok) exit 1 }
    ' "$reports/$id.tsv" "$scratch/inventory"
    mv "$scratch/inventory" "$dest/$id.inventory.tsv"
fi
