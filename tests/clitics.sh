#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
cat > train <<'DATA'
1-2	وكتب	_	_	_	_	_	_	_	SpaceAfter=No
1	و	و	CCONJ	_	_	2	cc	_	_
2	كتب	كَتَبَ	VERB	_	Voice=Act	0	root	_	_
2.1	حذف	حذف	VERB	_	_	_	_	2:dep	_
3	.	.	PUNCT	_	_	2	punct	_	_

1-2	للبيت	_	_	_	_	_	_	_	_
1	ل	ل	ADP	_	_	2	case	_	_
2	البيت	بيت	NOUN	_	Case=Gen	0	root	_	_

1	بيت	بيت	NOUN	_	Case=Nom	0	root	_	_
DATA
"$cli" train-clitics ar train > ar
awk -F '\t' 'BEGIN{OFS=FS} NF==10 {$7="_";$8="_";$9="_"} {print}' train > noheads
"$cli" train-clitics ar noheads | cmp ar -
args=(analyze ar --clitic-model ar)
text='وكتب. للبيت'
"$cli" analyze ar "$text" > base
"$cli" "${args[@]}" "$text" > predicted
jq -e --slurpfile ref base 'del(.words)==$ref[0] and [.words[].form]==["و","كتب",".","ل","البيت"] and .words[-1].token==2 and .words[1].lemma=="كَتَبَ"' predicted
CRISPNLP_CLITICS=0 "$cli" analyze ar --clitic-model missing "$text" | cmp base -
"$cli" "${args[@]}" --format expanded "$text" > expanded
awk -F '\t' 'NF>1 && NF!=10 {exit 1}' expanded
grep -qx $'1-2\tوكتب\t_\t_\t_\t_\t_\t_\t_\tStartByte=0|EndByte=8|SpaceAfter=No' expanded
grep -q $'^2\tالبيت\tبيت\tNOUN\t_\tCase=Gen\t_\t_\t_\t_$' expanded
"$cli" audit-clitics ar '' ar train > report
grep -qx $'component_joint\t0\t4\t4' report
grep -qx $'exact_ranges\t0\t2\t2' report
if "$cli" analyze he --clitic-model ar 'ספר'; then exit 1; fi
if "$cli" analyze ar --format expanded "$text"; then exit 1; fi
sed '$d' ar > broken
if "$cli" analyze ar --clitic-model broken "$text"; then exit 1; fi
head -2 train > short
if "$cli" train-clitics ar short; then exit 1; fi
if "$cli" train-clitics fa train; then exit 1; fi

# A productive prefix can restore an unwritten article. Preserve the
# printed Hebrew range and label an unseen stem even if it has no reading.
for noun in בית שוק כפר; do
    printf '1-3\tב%s\t_\t_\t_\t_\t_\t_\t_\t_\n' "$noun"
    printf '1\tב\tב\tADP\t_\t_\t3\tcase\t_\t_\n'
    printf '2\tה\tה\tDET\t_\tDefinite=Def\t3\tdet\t_\t_\n'
    printf '3\t%s\t%s\tNOUN\t_\tNumber=Sing\t0\troot\t_\t_\n\n' "$noun" "$noun"
done > hebrew
"$cli" train-clitics he hebrew > he
"$cli" analyze he --clitic-model he 'בפארק' | jq -e '
  [.words[].form]==["ב","ה","פארק"] and all(.words[]; .token==0) and
  .words[0].upos=="ADP" and .words[1].upos=="DET"'
# The same expansion at a different span never receives partial credit.
sed 's/בבית/ב בית/' hebrew > broken_span
"$cli" audit-clitics he '' he broken_span > report
grep -qx $'exact_ranges\t0\t2\t2' report
grep -qx $'component_forms\t0\t6\t6' report
sed '2s/^R/INVALID/' he > broken
if "$cli" analyze he --clitic-model broken 'בבית'; then exit 1; fi

# Project the learned boundaries only when they map exactly to this source.
"$cli" "${args[@]}" --format components --learned-splits "$text" | jq -e '
  [.[].text]==["و","كتب",".","للبيت"] and [.[].token]==[0,0,1,2] and
  [.[0].upos,.[1].upos]==["CCONJ","VERB"] and .[1].start_byte==2 and .[1].end_byte==8'
"$cli" analyze he --clitic-model he --format components --learned-splits 'בפארק' | jq -e '
  length==1 and .[0].text=="בפארק" and .[0].end_byte==10'
if "$cli" "${args[@]}" --learned-splits --format json "$text"; then exit 1; fi
if "$cli" analyze ar --format components --learned-splits "$text"; then exit 1; fi
if CRISPNLP_CLITICS=0 "$cli" "${args[@]}" --format components --learned-splits "$text"; then exit 1; fi

# A small calibration without sufficient support must preserve every byte.
"$cli" train-component-pos ar '' ar train > choices
"$cli" "${args[@]}" --format components --learned-splits "$text" > initial
"$cli" "${args[@]}" --format components --learned-splits --component-pos choices "$text" | cmp initial -
if "$cli" "${args[@]}" --format components --component-pos choices "$text"; then exit 1; fi
if "$cli" analyze he --clitic-model he --format components --learned-splits --component-pos choices 'בבית'; then exit 1; fi
