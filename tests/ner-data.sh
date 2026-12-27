#!/usr/bin/env bash
set -euo pipefail
tool=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
printf '1-2\tבבית\t_\t_\t_\t_\t_\t_\t_\t_\n1\tב\t_\t_\t_\t_\t_\t_\t_\t_\n2\tבית\t_\t_\t_\t_\t_\t_\t_\t_\n3\tלחם\t_\t_\t_\t_\t_\t_\t_\t_\n' > he.conllu
printf 'ב\tO\nבית\tB-GPE\nלחם\tE-GPE\n' > he.biose
"$tool" he he.conllu he.biose | jq -e '.text=="בבית לחם" and .label==[[0,8,"GPE"]]'
printf '\nא\tO\n' >> he.biose
if "$tool" he he.conllu he.biose; then exit 1; fi
printf '# id test\nدانشگاه _ _ B-ORG\nتهران _ _ I-ORG\n. _ _ O\n' > fa.conll
"$tool" fa fa.conll | jq -e '.text=="دانشگاه تهران ." and .label==[[0,13,"ORG"]]'
