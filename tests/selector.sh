#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
printf 'CrispNLP-pos-1\tla\nF\tbias\tNOUN\t3\n' > pos
printf 'CrispNLP-morph-1\tla\nW:NOUN:rosae\t1\t\tCase=Gen\n' > morph
printf 'CrispNLP-lemma-1\tla\nT\trosa\tNOUN\trosa\nEND\n' > lemma
cat > joint <<'MODEL'
CrispNLP-joint-1	la
R	rosae	NOUN	rosa	Case=Dat	1
R	rosae	NOUN	rosa	Case=Nom	2
END
MODEL
# The previous pipeline prefers Gen. The joint model breaks a tie in favor of Dat.
models=(la '' morph lemma pos joint)
analyze=(analyze la --morph morph --lemma-model lemma --pos-model pos --joint-model joint --format conllu)
for case in Gen Dat Nom Loc; do
    printf '1\trosae\trosa\tNOUN\t_\tCase=%s\t_\t_\t_\t_\n\n' "$case" > "$case"
    "$cli" select-examples "${models[@]}" "$case" > "$case.rows"
done
grep -q $'^-1\t' Gen.rows
grep -q $'^1\t' Dat.rows
awk -F '\t' 'BEGIN {OFS=FS} $1=="R" {$2=1} $1=="-1" {$1=1} {print}' Gen.rows | cmp - Dat.rows
# Neither analysis wins. A third dictionary choice exists only for Nom.
printf 'CrispNLP-choices-2\tla\nEND\n' | cmp - Loc.rows
grep -q $'^R\t2\t' Nom.rows
"$cli" train-selector la Nom.rows Nom.rows --rank > ranked
"$cli" "${analyze[@]}" --selector-model ranked rosae > third
grep -q $'^1\trosae\trosa\tNOUN\t_\tCase=Nom\t' third
printf 'CrispNLP-choices-2\tla\nR\t3\t5,6\nEND\n' > badfold
if "$cli" train-selector la Nom.rows badfold --rank; then exit 1; fi
cat Gen Dat Nom Loc > gold
printf '1\tsolis\tsol\tNOUN\t_\tCase=Gen\t_\t_\t_\t_\n' >> gold
"$cli" audit-inventory "${models[@]}" gold > inventory
grep -qx $'all\t0\t1\t1\t1\t1\t1\t0' inventory

for case in Gen Dat; do
    "$cli" train-selector la "$case.rows" "$case.rows" > "$case.sel"
    "$cli" train-selector la "$case.rows" "$case.rows" > repeat
    cmp repeat "$case.sel"
    "$cli" "${analyze[@]}" --selector-model "$case.sel" rosae > chosen
    grep -q $'^1\trosae\trosa\tNOUN\t_\tCase='"$case"$'\t' chosen
done
"$cli" audit-joint "${models[@]}" Gen --selector-model Gen.sel > report
grep -qx $'joint\t1\t1\t1\t0\t0\t1\t0\t0' report
"$cli" audit-joint "${models[@]}" Gen --selector-model Gen.sel --prior-retag > report
grep -qx $'joint\t1\t1\t1\t1\t1\t0\t0\t0' report
"$cli" "${analyze[@]}" rosae > full
CRISPNLP_SELECTOR=0 "$cli" "${analyze[@]}" --selector-model missing rosae | cmp full -
if "$cli" "${analyze[@]}" --selector-model Gen.sel --joint-retag rosae; then exit 1; fi
if "$cli" analyze la --selector-model Gen.sel rosae; then exit 1; fi
if "$cli" audit-joint "${models[@]}" gold --prior-retag; then exit 1; fi
if "$cli" train-selector la Nom.rows Dat.rows; then exit 1; fi
if "$cli" train-selector fa Gen.rows Dat.rows; then exit 1; fi
for bad in 'W\t12\t0' 'W\t12\t1\nW\t12\t1' 'W\t12\t-99999999999999999' 'W\tno\t4'; do
    printf 'CrispNLP-selector-1\tla\n%b\nEND\n' "$bad" > invalid
    if "$cli" "${analyze[@]}" --selector-model invalid rosae; then exit 1; fi
done
sed '$d' Gen.sel > incomplete
if "$cli" "${analyze[@]}" --selector-model incomplete rosae; then exit 1; fi
# The first change to VERB must not affect scoring the second word.
# The two FNV-1a keys are "new:VERB" and "lpos:NOUN>ADJ:NOUN".
cat > neighbors <<'DATA'
CrispNLP-joint-1	la
R	amat	VERB	amo	Mood=Ind	1
R	bona	ADJ	bonus	Case=Nom	1
END
DATA
cat > frozen <<'DATA'
CrispNLP-rank-2	la
W	1154676616089200444	1
W	1297004132253656658	1
END
DATA
"$cli" analyze la --pos-model pos --joint-model neighbors --selector-model frozen --format conllu 'amat bona' > sentence
grep -q $'^1\tamat\tamo\tVERB\t' sentence
grep -q $'^2\tbona\tbonus\tADJ\t' sentence
