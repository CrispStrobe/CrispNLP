#!/usr/bin/env bash
set -euo pipefail
tool=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
printf '%s\n' '{"text":"مُحَمَّد","label":[]}' '{"text":"زيد","label":[[0,3,"PER"]]}' > train.jsonl
printf '%s\n' '{"text":"محمد","label":[[0,4,"PER"]]}' > dev.jsonl
"$tool" exclude ar jsonl train.jsonl dev.jsonl > result
tail -1 train.jsonl | cmp - result
printf '1-2\tmecum\t_\t_\t_\t_\t_\t_\t_\t_\n1\tme\t_\t_\t_\t_\t_\t_\t_\t_\n2\tcum\t_\t_\t_\t_\t_\t_\t_\t_\n\n' > train.conllu
printf '1\tRoma\tRoma\tPROPN\t_\t_\t_\t_\t_\t_\n\n' > keep
cat keep >> train.conllu
printf '1\tMECUM\t_\t_\t_\t_\t_\t_\t_\t_\n' > dev.conllu
"$tool" exclude la conllu train.conllu dev.conllu | cmp - keep
if "$tool" exclude la conllu keep keep; then exit 1; fi
