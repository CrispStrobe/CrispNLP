#!/usr/bin/env bash
set -euo pipefail
prepare=$1
cli=$2
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
printf '1\tamo\tamo\tVERB\t_\tMood=Ind\t_\t_\t_\t_\n2\trosas\trosa\tNOUN\t_\tCase=Acc\t_\t_\t_\t_\n' > fit
"$cli" train-pos la fit > la.pos
awk -F '\t' 'BEGIN { OFS=FS } { $3="changed"; $6="_"; print }' fit > revised
"$cli" train-pos la revised > repeat
cmp la.pos repeat
"$cli" analyze la --pos-model la.pos --format conllu 'amo rosas' > predicted
grep -q $'^1\tamo\t[^\t]*\tVERB\t' predicted
grep -q $'^2\trosas\t[^\t]*\tNOUN\t' predicted
if "$cli" analyze he --pos-model la.pos hello; then exit 1; fi
if "$cli" train-lemma la fit --unpointed; then exit 1; fi
printf 'CrispNLP-pos-1\tla\n' > empty
if "$cli" analyze la --pos-model empty hello; then exit 1; fi
printf 'كتاب\tكِتَابٌ\tN;SG;NDEF;NOM\nكتاب\tكِتَابًا\tN;SG;NDEF;ACC\nك ك\tك ك\tN;SG\n' > ara
"$prepare" unimorph ara .
cat ar_ara-ud-*.conllu > all
[[ $(grep -c 'Definite=Ind|Number=Sing' all) == 2 ]]
[[ ! -s ar_ara-ud-dev.conllu || ! -s ar_ara-ud-train.conllu ]]
printf '1\tكَتَبُوا\tكتب\tVERB\t_\t_\t_\t_\t_\t_\n' > ar.fit
"$cli" train-lemma ar ar.fit --unpointed > ar.lemma
printf 'CrispNLP-pos-1\tar\nF\tbias\tVERB\t1\n' > ar.pos
"$cli" analyze ar --pos-model ar.pos --lemma-model ar.lemma --format conllu 'دَرَسُوا' > predicted
grep -q $'^1\tدَرَسُوا\tدرس\tVERB\t' predicted
cat > qm <<'DATA'
sina_id,surah_number,verse_number,verse,word_position,word,POS,qabas_lemma_id,qabas_lemma
1,10,5,"a,""b""",2,سَارَ,فعل ماضي,0,سَارَ1 | سار ب
2,1,1,a,1,ٱلْقَلَمُ,اسم,0,قَلَمٌ
3,10,5,a,1,فِي,حرف جر,0,في | من
DATA
"$prepare" quranmorph qm .
grep -q $'^1\tالقلم\tقلم\tNOUN\t' ar_qm-ud-train.conllu
grep -q $'^1\tفي\t_\t_\t' ar_qm-ud-dev.conllu
grep -q $'^2\tسار\tسار\tVERB\t_\tAspect=Perf\t' ar_qm-ud-dev.conllu
tail -1 qm > duplicate
cat duplicate >> qm
if "$prepare" quranmorph qm .; then exit 1; fi
