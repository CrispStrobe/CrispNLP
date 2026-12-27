#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
# First word ties locally. Only the VERB -> NOUN transition has weight.
# The unsigned feature ID is FNV-1a of the bytes of "TVERB:NOUN".
cat > scored <<'DATA'
CrispNLP-joint-1	la
R	legit	NOUN	lex	Case=Nom	2
R	legit	VERB	lego	Mood=Ind	2
R	librum	NOUN	liber	Case=Acc	1
W	458181048605003320	4
END
DATA
args=(analyze la --format conllu --joint-model scored)
"$cli" "${args[@]}" 'legit librum' > paired
grep -q $'^1\tlegit\tlego\tVERB\t_\tMood=Ind\t' paired
grep -q $'^2\tlibrum\tliber\tNOUN\t_\tCase=Acc\t' paired
printf 'legit\nlibrum\n' | "$cli" "${args[@]}" --lines > separate
grep -q $'^1\tlegit\tlex\tNOUN\t_\tCase=Nom\t' separate
"$cli" "${args[@]}" 'legit ignotum librum' > gap
grep -q $'^1\tlegit\tlex\tNOUN\t_\tCase=Nom\t' gap
printf 'CrispNLP-pos-1\tla\nF\tbias\tADJ\t3\n' > tagger
"$cli" "${args[@]}" --pos-model tagger 'legit ignotum' > tagged
grep -q $'^2\tignotum\t_\tADJ\t' tagged
"$cli" analyze la 'legit librum' > original
CRISPNLP_JOINT=0 "$cli" analyze la --joint-model missing 'legit librum' > disabled
cmp original disabled
printf '1\tlegit\tlego\tVERB\t_\tMood=Ind\t0\troot\t_\t_\n2\tlibrum\tliber\tNOUN\t_\tCase=Acc\t1\tobj\t_\t_\n\n1\tlegit\tlex\tNOUN\t_\tCase=Nom\t0\troot\t_\t_\n' > corpus
"$cli" train-joint la corpus > fitted
awk -F '\t' 'BEGIN { OFS=FS } NF { $7="_"; $8="_" } { print }' corpus > revised
"$cli" train-joint la revised > repeat
cmp fitted repeat
"$cli" analyze la --joint-model fitted --format conllu 'legit librum' > decoded
cmp paired decoded
if "$cli" analyze fa --joint-model scored example; then exit 1; fi
for bad in 'W\t1\t99999999999999999' 'R\ta\tNOUN\tb\t_\t0' 'R\ta\t_\tb\t_\t1' 'W\t2\t1\nW\t2\t1'; do
    printf 'CrispNLP-joint-1\tla\nR\ta\tNOUN\ta\t_\t1\n%b\nEND\n' "$bad" > invalid
    if "$cli" analyze la --joint-model invalid a; then exit 1; fi
done
sed '$d' scored > invalid
if "$cli" analyze la --joint-model invalid legit; then exit 1; fi
printf 'CrispNLP-morph-1\tla\nW:NOUN:librum\t3\ter\tCase=Dat\n' > base
printf 'CrispNLP-pos-1\tla\nF\tbias\tNOUN\t3\n' > noun
"$cli" "${args[@]}" --joint-retag --pos-model noun --morph base 'legit librum' > retained
grep -q $'^1\tlegit\tlego\tVERB\t_\tMood=Ind\t' retained
grep -q $'^2\tlibrum\tliber\tNOUN\t_\tCase=Dat\t' retained
for stem in ros vit caus stell port vi; do
    printf '1\t%sas\t%sa\tNOUN\t_\tCase=Acc\t_\t_\t_\t_\n\n' "$stem" "$stem"
done > paradigms
"$cli" train-joint la paradigms --suffixes > edits
"$cli" analyze la --joint-model edits --format conllu 'mensas' > new
grep -q $'^1\tmensas\tmensa\tNOUN\t_\tCase=Acc\t' new
