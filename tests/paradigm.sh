#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

printf 'CrispNLP-pos-1\tla\nF\tbias\tNOUN\t1\n' > tagger
printf 'CrispNLP-morph-1\tla\nW:NOUN:rosae\t1\t\tCase=Nom\nW:NOUN:mensae\t1\t\tCase=Nom\n' > morph
for stem in ros stell port silv vi caus cur terr; do
    printf '1\t%sae\t%sa\tNOUN\t_\tCase=Gen\t0\troot\t_\t_\n\n' "$stem" "$stem"
done > fit
cat >> fit <<'CONLLU'
1-2	mecum	_	_	_	_	_	_	_	_
1	me	ego	PRON	_	Case=Abl	2	nmod	_	_
2	cum	cum	ADP	_	_	0	root	_	_
2.1	erat	sum	AUX	_	Tense=Past	_	_	2:dep	_
3	incerta	_	NOUN	_	_	2	dep	_	_
CONLLU
"$cli" train-paradigm la fit > model

# Component rows, empty nodes and unlabelled rows supply no feature targets.
# Reference dependency columns never contribute to a fitted model.
awk -F '\t' '
    BEGIN { OFS=FS }
    NF==10 {
        $7="_"; $8="_"; $9="_"
        if ($1 ~ /[-.]/ || $2=="me" || $2=="cum" || $3=="_")
            $6="Case=Acc"
    }
    { print }
' fit > revised
"$cli" train-paradigm la revised > repeat
cmp model repeat

args=(analyze la --pos-model tagger --morph morph --format json)
sentence='rosae mensae incerta'
"$cli" "${args[@]}" "$sentence" > before
"$cli" "${args[@]}" --paradigm-model model "$sentence" > unseen
"$cli" "${args[@]}" --paradigm-model model --paradigm-all "$sentence" > all
jq -e '
    [.readings[] | [.upos,.lemma,.feats,.feature_source]]
    == [["NOUN","rosa","Case=Nom",null], ["NOUN","mensa","Case=Gen","paradigm-unseen"], ["NOUN","","",null]]
' unseen
jq -e '
    [.readings[] | [.upos,.lemma,.feats,.feature_source]]
    == [["NOUN","rosa","Case=Gen","paradigm-seen"], ["NOUN","mensa","Case=Gen","paradigm-unseen"], ["NOUN","","",null]]
' all
for output in unseen all; do
    jq -e --slurpfile ref before '
        del(.readings[].feats,.readings[].feature_source) == ($ref[0] | del(.readings[].feats,.readings[].feature_source))
    ' "$output"
done

CRISPNLP_PARADIGM=0 "$cli" "${args[@]}" --paradigm-model missing "$sentence" > disabled
cmp before disabled
"$cli" train-context la fit > context
sed '$d' model > incomplete
sed '1s/.*/invalid/' model > wrong_header
for bad in incomplete wrong_header context; do
    if "$cli" "${args[@]}" --paradigm-model "$bad" "$sentence"; then exit 1; fi
done
if "$cli" "${args[@]}" --context-model model "$sentence"; then exit 1; fi
if "$cli" analyze grc --paradigm-model model 'λόγος'; then exit 1; fi
if "$cli" "${args[@]}" --paradigm-all "$sentence"; then exit 1; fi

# A controlled two-label example isolates the predicted lemma. The form
# and POS remain identical while a different lemma reverses the decision.
cat > controlled <<'MODEL'
CrispNLP-paradigm-1	la
B	NOUN	Case=Gen
B	NOUN	Case=Nom
K	rosae
F	@NOUN:lemma=mensa	2	10
END
MODEL
printf 'CrispNLP-morph-1\tla\nW:NOUN:mensae\t0\t\tCase=Acc\n' > identity
"$cli" "${args[@]}" --paradigm-model controlled mensae | jq -e '.readings[0].feats=="Case=Nom"'
"$cli" analyze la --pos-model tagger --morph identity --paradigm-model controlled mensae |
    jq -e '.readings[0].lemma=="mensae" and .readings[0].feats=="Case=Gen"'
sed '/^K/d' controlled > without_forms
if "$cli" "${args[@]}" --paradigm-model without_forms mensae; then exit 1; fi

# Same unpointed verb and lemma. Only the vowel pattern gives away
# the passive voice. No joint model or supplied POS tags are needed.
printf 'CrispNLP-pos-1\tar\nF\tbias\tVERB\t1\n' > ar.pos
printf 'CrispNLP-lemma-1\tar\nT\tكتب\tVERB\tكتب\nEND\n' > ar.lemma
cat > ar.paradigm <<'MODEL'
CrispNLP-paradigm-1	ar
B	VERB	Voice=Act
B	VERB	Voice=Pass
K	كَتَبَ
F	@VERB:form-v:#ُ#ِ#َ	2	10
END
MODEL
printf '1\tكَتَبَ\tكتب\tVERB\t_\tVoice=Act\t_\t_\t_\t_\n\n1\tكُتِبَ\tكتب\tVERB\t_\tVoice=Pass\t_\t_\t_\t_\n' > ar.dev
sed 's/Voice=Pass/Voice=Act/' ar.dev > ar.baseline
"$cli" train ar ar.baseline > ar.morph
audit=(audit-paradigm ar '' ar.morph ar.lemma ar.pos ar.paradigm ar.dev)
"$cli" "${audit[@]}" > ar.unseen
"$cli" "${audit[@]}" --paradigm-all > ar.all
for report in ar.unseen ar.all; do
    grep -qx $'joint\t2\t2\t2\t1\t1\t1\t0\t0' "$report"
    grep -qx $'path_unseen\t1\t1\t1\t0\t0\t1\t0\t0' "$report"
done
grep -q $'^path_retained\t1\t' ar.unseen
grep -q $'^path_seen\t1\t' ar.all
if "$cli" "${audit[@]}" --joint-retag; then exit 1; fi
if "$cli" train-lemma la fit --vocalized; then exit 1; fi
if "$cli" train-lemma ar ar.dev --unknown; then exit 1; fi
"$cli" train-lemma ar ar.dev --vocalized > ar.vowel
grep -qx $'CrispNLP-lemma-vocalized-1\tar' ar.vowel
if "$cli" analyze fa --lemma-model ar.vowel 'در'; then exit 1; fi
