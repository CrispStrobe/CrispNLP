#!/usr/bin/env bash
# Optional development breakdown. Verify that every original sentence
# is present before scoring and that counts reconstruct the pooled scores.
set -euo pipefail
cd "$(dirname "$0")/.."
dest=$(mktemp -d "out/panels.XXXXXXXX")
cleanup_panel_files() {
    for file in "$dest"/*.conllu "$dest/words" "$dest/summary.tsv"; do
        if [ -f "$file" ]; then unlink "$file"; fi
    done
    rmdir "$dest"
}
trap cleanup_panel_files EXIT
export LC_ALL=C
awk -F '\t' '
    $2 ~ /^(LUK|EPH|PHP) / && !seen[$1]++ && $9 != "" && $11 != "" && $9 !~ / / {
        split($2,ref," ")
        print ref[1] "\t" $9
    }' inputs/grc.tsv > "$dest/words"
awk -F '\t' -v dir="$dest" '
    NF {
        if ((getline line < (dir "/words"))!=1) exit 1
        split(line,row,"\t")
        if (row[2]!=$2 || ($1!=1 && book!=row[1])) exit 1
        book=row[1]
        print > (dir "/" book ".conllu")
    }
    !NF && book { print "" > (dir "/" book ".conllu") }
    END { if ((getline line < (dir "/words"))!=0) exit 1 }
' inputs/grc-dev.conllu
awk -v dir="$dest" '
    /^# protocol = / {
        if ($4 !~ /^[0-9]+_pt[mv]_[0-9]+\.docx?$/) exit 1
        protocol=$4
    }
    {sentence=sentence $0 "\n"}
    !NF {
        if(!protocol) exit 1
        printf "%s",sentence > (dir "/" protocol ".conllu")
        sentence=protocol=""
    }
    END { if (sentence!="") exit 1 }
' inputs/he-dev.conllu
score_panel() {
    local lang=$1 file=$2 name
    name=$(basename "$file" .conllu)
    local args=()
    if [ "$lang" = grc ]; then
        args=(out/grc-fit.lemma "$file" inputs/grc.folio)
    else
        args=(out/he-all.lemma "$file")
    fi
    build/crispnlp audit-lemma "$lang" "inputs/$lang.gguf" "out/$lang.split.morph" "${args[@]}" |
        awk -v lang="$lang" -v unit="$name" 'BEGIN {OFS="\t"} $1=="lemma" {print lang,unit,$2,$3,$5,$7,$8}'
}
{
    printf 'language\tunit\ttargets\tcorrect\tprior\tcorrected\tlost\n'
    for book in LUK EPH PHP; do score_panel grc "$dest/$book.conllu"; done
    for doc in "$dest"/*.doc*.conllu; do score_panel he "$doc"; done
} > "$dest/summary.tsv"
for lang in grc he; do
    pooled=out/grc.pack.metrics.tsv
    if [ "$lang" = he ]; then pooled=out/he-all.rank.metrics.tsv; fi
    awk -v lang="$lang" '
        NR==FNR && $1=="lemma" {found=1; n=$2; k=$3; b=$5; fixed=$7; lost=$8}
        NR!=FNR && $1==lang {n-=$3; k-=$4; b-=$5; fixed-=$6; lost-=$7}
        END {if(!found || n || k || b || fixed || lost) exit 1}
    ' "$pooled" "$dest/summary.tsv"
done
cp "$dest/summary.tsv" out/panels.metrics.tsv
cat out/panels.metrics.tsv
