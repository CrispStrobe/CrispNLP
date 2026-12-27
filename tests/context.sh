#!/usr/bin/env bash
set -euo pipefail
cli=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
printf 'CrispNLP-pos-1\tla\nF\tbias\tNOUN\t1\n' > tagger
args=(analyze la --pos-model tagger --format conllu)
for i in 1 2 3; do
    printf '1\trosae\trosa\tNOUN\t_\tCase=Gen\t_\t_\t_\t_\n2\todor\todor\tNOUN\t_\tCase=Nom\t_\t_\t_\t_\n\n'
    printf '1\trosae\trosa\tNOUN\t_\tCase=Dat\t_\t_\t_\t_\n2\taquam\taqua\tNOUN\t_\tCase=Acc\t_\t_\t_\t_\n\n'
done > fit
awk -F '\t' 'BEGIN { OFS=FS } NF { $3="other"; $7=0; $8="root" } { print }' fit > other
for mode in simple agreement wide compact; do
    opts=()
    if [[ $mode == agreement ]]; then opts=(--agreement); fi
    if [[ $mode == wide ]]; then opts=(--wide); fi
    if [[ $mode == compact ]]; then opts=(--compact); fi
    "$cli" train-context la fit "${opts[@]}" > model
    "$cli" train-context la other "${opts[@]}" > repeat
    cmp model repeat
    "$cli" "${args[@]}" --context-model model 'rosae odor' > gen
    "$cli" "${args[@]}" --context-model model 'rosae aquam' > dat
    grep -q $'^1\trosae\t_\tNOUN\t_\tCase=Gen\t' gen
    grep -q $'^1\trosae\t_\tNOUN\t_\tCase=Dat\t' dat
    "$cli" "${args[@]}" 'rosae aquam' > prior
    CRISPNLP_CONTEXT=0 "$cli" "${args[@]}" --context-model missing 'rosae aquam' > disabled
    cmp prior disabled
done
# Every first pass ties on Acc. The next word should trigger Nom even
# when the neighbor's own second-pass prediction will change.
printf 'CrispNLP-agreement-1\tla\nB\tNOUN\tCase=Acc\nB\tNOUN\tCase=Nom\nF\t>Case=Acc\t2\t10\nEND\n' > frozen
printf 'uno duo tres\nuno\n' | "$cli" "${args[@]}" --context-model frozen --lines > predicted
awk -F '\t' '$1 ~ /^[0-9]+$/ {print $6}' predicted > tags
printf 'Case=Nom\nCase=Nom\nCase=Acc\nCase=Acc\n' > expected
cmp tags expected
if "$cli" analyze he --context-model model hello; then exit 1; fi
for bad in 'F\tw\t7\t1' 'L\tNOUN\trosae\t2' 'F\tw\t1\t9999999999999999999' 'F\tw\t1\t2\t1\t2'; do
    printf 'CrispNLP-context-1\tla\nB\tNOUN\tCase=Nom\n%b\nEND\n' "$bad" > invalid
    if "$cli" "${args[@]}" --context-model invalid rosae; then exit 1; fi
done
sed '$d' frozen > invalid
if "$cli" "${args[@]}" --context-model invalid rosae; then exit 1; fi
# Mask unsupported targets and multiword components while retaining surfaces.
printf '1-2\tmecum\t_\t_\t_\t_\t_\t_\t_\t_\n1\tme\tego\tPRON\t_\tCase=Abl\t_\t_\t_\t_\n2\tcum\tcum\tADP\t_\t_\t_\t_\t_\t_\n3\tRoma\tRoma\tNOUN\t_\t_\t_\t_\t_\t_\n' > ranges
"$cli" train-context la ranges --wide > masked
printf 'CrispNLP-wide-1\tla\nB\tNOUN\t_\nEND\n' > expected
cmp masked expected
if "$cli" train-context la fit --unknown; then exit 1; fi
