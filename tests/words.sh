#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > train <<'DATA'
1-2	وكتب	_	_	_	_	_	_	_	_
1	و	و	CCONJ	_	_	2	cc	_	_
2	كتب	كَتَبَ	VERB	_	Voice=Act	0	root	_	_

1	بيت	بيت	NOUN	_	Case=Nom	0	root	_	_
DATA
"$cli" train-clitics ar train > ar
cp train fit
printf '\n1\tقرأ\tقَرَأَ\tVERB\t_\tVoice=Act\t0\troot\t_\t_\n' >> fit
"$cli" train-words ar fit > words
args=(analyze ar --clitic-model ar)
"$cli" "${args[@]}" 'وكتب' > baseline
"$cli" "${args[@]}" --word-model words --word-backoff 'وكتب' | cmp baseline -
CRISPNLP_WORDS=0 "$cli" "${args[@]}" --word-model missing 'وكتب' | cmp baseline -
"$cli" "${args[@]}" --word-model words 'قرأ' | jq -e '.words[0].lemma=="قَرَأَ"'
"$cli" "${args[@]}" --word-model words --format expanded 'وكتب' | grep -q $'^2\tكتب\tكَتَبَ\tVERB\t_\tVoice=Act\t'
"$cli" audit-words ar '' ar words train > report
grep -qx $'component_joint\t2\t2\t2\t2\t2\t0\t0\t0' report
grep -qx $'single_case\t1\t1\t1\t1\t1\t0\t0\t0' report
sed 's/وكتب/و كتب/' train > split
"$cli" audit-words ar '' ar words split --word-backoff > report
grep -qx $'component_forms\t2\t0\t2\t0\t0\t0\t0\t2' report
sed '$d' words > broken
if "$cli" "${args[@]}" --word-model broken 'وكتب'; then exit 1; fi
if "$cli" analyze ar --word-model words 'وكتب'; then exit 1; fi
if "$cli" "${args[@]}" --word-backoff 'وكتب'; then exit 1; fi
if "$cli" train-words fa fit; then exit 1; fi
tail -1 train > single
if "$cli" train-words ar single; then exit 1; fi
if CRISPNLP_WORDS=0 "$cli" audit-words ar '' ar words train; then exit 1; fi
if CRISPNLP_CLITICS=0 "$cli" audit-words ar '' ar words train; then exit 1; fi
# Use a real Hebrew range and a case value inside a longer bundle.
cat > hebrew <<'DATA'
1-2	הבית	_	_	_	_	_	_	_	_
1	ה	ה	DET	_	Definite=Def	2	det	_	_
2	בית	בית	NOUN	_	Gender=Masc|Number=Sing	0	root	_	_

1	אני	אני	PRON	_	Case=Nom|Number=Sing	0	root	_	_
DATA
"$cli" train-clitics he hebrew > split-he
"$cli" train-words he hebrew > words-he
if "$cli" "${args[@]}" --word-model words-he 'وكتب'; then exit 1; fi
"$cli" audit-words he '' split-he words-he hebrew > report
grep -qx $'all_joint\t3\t3\t3\t3\t3\t0\t0\t0' report
grep -qx $'single_case\t1\t1\t1\t1\t1\t0\t0\t0' report

# A peer receives only predicted forms. Altering the reference segmentation
# without changing its printed text must leave the export unchanged.
"$cli" export-words ar '' ar train > forms
printf '%s\n' '["و","كتب"]' '["بيت"]' | cmp forms -
cat > unexpanded <<'DATA'
1	وكتب	وكتب	VERB	_	Voice=Act	0	root	_	_

1	بيت	بيت	NOUN	_	Case=Nom	0	root	_	_
DATA
"$cli" export-words ar '' ar unexpanded | cmp forms -
tail -n +2 train > peer
compare=("$cli" compare-words ar '' ar words)
"${compare[@]}" train peer > report
grep -qx $'all_joint\t3\t3\t3\t3\t3\t0\t0\t0' report
"${compare[@]}" unexpanded peer > report
grep -qx $'all_joint\t2\t1\t2\t1\t1\t0\t0\t1' report
grep -qx $'agreed_joint_predictions\t3\t1\t3\t1\t1\t0\t0\t2' report
sed 's/Voice=Act/Voice=Pass/;s/Case=Nom/Case=Gen/' peer > changed
"${compare[@]}" train changed > report
grep -qx $'joint_peer_features\t3\t3\t3\t1\t1\t2\t0\t0' report
grep -qx $'joint_peer_lemma\t3\t3\t3\t3\t3\t0\t0\t0' report
"${compare[@]}" train changed --review > review
grep -qx $'1\t0\t8\t2\tكتب\tVERB\tكَتَبَ\tVoice=Act\tVERB\tكَتَبَ\tVoice=Pass' review
test "$(wc -l < review)" -eq 3
sed 's/كتب/قرأ/' peer > spelling
sed '2s/^2/1/' peer > ids
head -n 2 peer > short
cat peer peer > extra
for bad in train spelling ids short extra; do
    if "${compare[@]}" train "$bad"; then exit 1; fi
done
if CRISPNLP_CLITICS=0 "$cli" export-words ar '' ar train; then exit 1; fi

# A one-label case model can change an existing attribute but cannot
# introduce case on a verb, change the lemma or drop other attributes.
sed 's/Case=Nom/Animacy=Inan|Case=Nom|Number=Sing/' train > rich
"$cli" train-clitics ar rich > rich-clitics
"$cli" train-words ar rich > rich-words
sed 's/Case=Nom/Case=Gen/' rich > gen
"$cli" train-case ar gen > cases
richargs=(analyze ar --clitic-model rich-clitics --word-model rich-words)
"$cli" "${richargs[@]}" --case-model cases 'بيت' |
  jq -e '.words[0].feats=="Animacy=Inan|Case=Gen|Number=Sing" and .words[0].lemma=="بيت"'
"$cli" audit-words ar '' rich-clitics rich-words rich --case-model cases > report
grep -qx $'single_case\t1\t0\t1\t1\t0\t0\t1\t0' report
grep -qx $'component_joint\t2\t2\t2\t2\t2\t0\t0\t0' report
CRISPNLP_CASE=0 "$cli" "${richargs[@]}" --case-model missing 'بيت' |
  jq -e '.words[0].feats=="Animacy=Inan|Case=Nom|Number=Sing"'
if "$cli" train-case he hebrew; then exit 1; fi
if "$cli" "${args[@]}" --case-model cases 'بيت'; then exit 1; fi
if "$cli" "${richargs[@]}" --case-model cases --word-backoff 'بيت'; then exit 1; fi
if "$cli" "${richargs[@]}" --case-model rich-words 'بيت'; then exit 1; fi
sed 's/Case=Gen/Case=Gen|Number=Sing/' cases > bad
if "$cli" "${richargs[@]}" --case-model bad 'بيت'; then exit 1; fi
sed 's/NOUN/NUM/' rich > numeral
sed 's/NOUN/NUM/' gen > numeral-gen
"$cli" train-clitics ar numeral > num-clitics
"$cli" train-words ar numeral > num-words
"$cli" train-case ar numeral-gen > num-cases
"$cli" audit-words ar '' num-clitics num-words numeral --case-model num-cases > report
grep -qx $'joint_NUM\t1\t1\t1\t1\t1\t0\t0\t0' report
"$cli" compare-words ar '' rich-clitics rich-words rich peer --case-model cases --review > review
grep -q $'^2\t0\t6\t1\tبيت\tNOUN\tبيت\tAnimacy=Inan|Case=Gen|Number=Sing\t' review
if "${compare[@]}" train changed --review --review; then exit 1; fi
# A missing tag is an error. Empty nodes and extra peer words fail alignment.
sed $'s/\tVERB\t/\t_\t/' peer > missed
"${compare[@]}" train missed > report
grep -qx $'all_pos\t3\t3\t3\t2\t2\t1\t0\t0' report
sed '2s/^2/1.1/' peer > node
if "${compare[@]}" train node; then exit 1; fi
