#!/usr/bin/env bash
# Read normalized, unpointed reports from stdin. Run from the native build directory.
set -euo pipefail
options=()
if [[ ${1:-} == --explicit-la ]]; then
    options+=(--explicit-la)
    shift
fi
if [[ ${1:-} == --vowel-spelling ]]; then
    options+=(--vowel-spelling)
    shift
fi
placement=0
if [[ ${1:-} == --placement ]]; then
    placement=1
    shift
fi
if [[ $# != 1 || ! -d $1 ]]; then
    echo "Usage: restore_arabic.sh [--explicit-la] [--vowel-spelling] [--placement] MODEL_DIRECTORY" >&2
    exit 2
fi
root=$1
binary=${CRISPNLP_TASHKEEL:-./crispnlp-tashkeel}
if (( placement )); then
    if [[ ! -s $root/placement.txt || ! -s $root/reviser.gguf ]]; then
        echo "Placement requires placement.txt and the compact pair" >&2
        exit 2
    fi
    options+=(--placement "$root/placement.txt")
fi
if [[ -f $root/reviser.gguf ]]; then
    exec "$binary" ${options[@]+"${options[@]}"} --compact "$root/pilot.gguf" "$root/reviser.gguf"
fi
if [[ -f $root/rank.txt ]]; then
    options+=(--rank "$root/rank.txt")
fi
extra=()
if [[ -f $root/words-weights.txt || -f $root/words.bin ]]; then
    params=words-weights.txt
    extra=("$root/patterns.bin" "$root/network.bin" "$root/words.bin")
elif [[ -f $root/patterns-network-weights.txt || -f $root/network.bin ]]; then
    params=patterns-network-weights.txt
    extra=("$root/patterns.bin" "$root/network.bin")
elif [[ -f $root/patterns-weights.txt || -f $root/patterns.bin ]]; then
    params=patterns-weights.txt
    extra=("$root/patterns.bin")
else
    params=weights.txt
fi
# The + expansion keeps empty arrays valid with nounset in Bash 3.
files=("$root/pilot.gguf" "$root/readings.txt" "$root/$params" ${extra[@]+"${extra[@]}"})
for file in "${files[@]}"; do
    if [[ ! -s $file ]]; then
        echo "Missing or empty model component $file" >&2
        exit 2
    fi
done
"$binary" ${options[@]+"${options[@]}"} "${files[@]}" | cut -f2
