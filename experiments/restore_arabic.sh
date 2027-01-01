#!/usr/bin/env bash
# Read normalized, unpointed reports from stdin. Run from the native build directory.
set -euo pipefail
binary=${CRISPNLP_TASHKEEL:-./crispnlp-tashkeel}
if [[ ${1:-} == --reader-spelling && $# == 2 ]]; then
    exec "$binary" --reader-spelling "$2"
elif [[ ${1:-} == fit-output && $# == 3 ]]; then
    exec "$binary" "$@"
elif [[ ( ${1:-} == fit-solo && $# == 2 ) || ( ${1:-} == --solo && $# == 3 ) ]]; then
    exec "$binary" "$@"
elif [[ ${1:-} == --votes && ( $# == 7 || $# == 8 ) ]]; then
    exec "$binary" "$@"
elif [[ ${1:-} == train-support && $# -ge 2 ]]; then
    exec "$binary" "$@"
elif [[ ( ${1:-} == fit-stack || ${1:-} == fit-stack-scales || ${1:-} == fit-stack-choice ) && ( $# == 4 || $# == 5 ) ]]; then
    exec "$binary" "$@"
elif [[ ${1:-} == --stack && ( $# == 5 || $# == 6 ) ]]; then
    exec "$binary" "$@"
elif [[ ( ${1:-} == fit-joint-pair && $# == 4 ) || ( ${1:-} == --joint-pair && $# == 5 ) ]]; then
    exec "$binary" "$@"
elif [[ ( ${1:-} == --joint-letters || ${1:-} == fit-joint || ${1:-} == fit-joint-split ) && ( $# == 3 || $# == 4 ) ]]; then
    exec "$binary" "$@"
elif [[ ${1:-} == --joint-profile && ( $# == 4 || $# == 5 ) ]]; then
    exec "$binary" "$@"
elif [[ ${1:-} == --word-beam && $# == 3 ]]; then
    exec "$binary" --word-beam "$2" "$3"
elif [[ ${1:-} == --context-rank && $# == 3 ]]; then
    exec "$binary" --context-rank "$2" "$3"
elif [[ ${1:-} == --rescore && $# == 2 ]]; then
    exec "$binary" --rescore "$2/vowels.txt" "$2/evidence.txt" "$2/pilot.gguf" "$2/reviser.gguf"
elif [[ ( ${1:-} == fit-edition || ${1:-} == fit-stable ) && $# == 2 ]]; then
    exec "$binary" "$1" "$2/placement.txt" "$2/pilot.gguf" "$2/reviser.gguf"
elif [[ ${1:-} == --edition && $# == 3 ]]; then
    exec "$binary" --edition "$2" "$3/placement.txt" "$3/pilot.gguf" "$3/reviser.gguf"
fi
options=()
if [[ ${1:-} == --explicit-la ]]; then
    options+=(--explicit-la)
    shift
fi
if [[ ${1:-} == --vowel-spelling ]]; then
    options+=(--vowel-spelling)
    shift
fi
if [[ ${1:-} == --final-tanwin ]]; then
    if [[ $# != 3 || ${2:-} != --base ]]; then
        echo "Use --vowel-spelling --final-tanwin --base MODEL" >&2
        exit 2
    fi
    options+=(--final-tanwin)
    shift
fi
if [[ ${1:-} == --base && $# == 2 ]]; then
    exec "$binary" ${options[@]+"${options[@]}"} --base "$2"
fi
placement=0
if [[ ${1:-} == --placement ]]; then
    placement=1
    shift
fi
if [[ $# != 1 || ! -d $1 ]]; then
    echo "Usage: restore_arabic.sh [--explicit-la] [--vowel-spelling] [--placement] MODEL_DIRECTORY" >&2
    echo "   or: restore_arabic.sh [--explicit-la] [--vowel-spelling [--final-tanwin]] --base MODEL" >&2
    echo "   or: restore_arabic.sh --reader-spelling MODEL" >&2
    echo "   or: restore_arabic.sh fit-joint|fit-joint-split JOINT [RANKER] MODEL" >&2
    echo "   or: restore_arabic.sh fit-output PENALTY TRAINING_MODEL" >&2
    echo "   or: restore_arabic.sh fit-solo MODEL" >&2
    echo "   or: restore_arabic.sh --solo PROFILE MODEL" >&2
    echo "   or: restore_arabic.sh train-support TRAIN [...]" >&2
    echo "   or: restore_arabic.sh --votes VOTES SUPPORT PROFILE JOINT [RANKER] BASE GRU" >&2
    echo "   or: restore_arabic.sh fit-stack|fit-stack-scales|fit-stack-choice JOINT [RANKER] BASE GRU" >&2
    echo "   or: restore_arabic.sh --stack PROFILE JOINT [RANKER] BASE GRU" >&2
    echo "   or: restore_arabic.sh fit-joint-pair JOINT MODEL SECOND" >&2
    echo "   or: restore_arabic.sh --joint-pair PROFILE JOINT MODEL SECOND" >&2
    echo "   or: restore_arabic.sh --joint-profile PROFILE JOINT [RANKER] MODEL" >&2
    echo "   or: restore_arabic.sh --joint-letters JOINT [RANKER] MODEL" >&2
    echo "   or: restore_arabic.sh --word-beam RANKER MODEL" >&2
    echo "   or: restore_arabic.sh --context-rank WEIGHTS MODEL" >&2
    echo "   or: restore_arabic.sh --rescore MODEL_DIRECTORY" >&2
    echo "   or: restore_arabic.sh fit-edition|fit-stable MODEL_DIRECTORY | --edition PROFILE MODEL_DIRECTORY" >&2
    exit 2
fi
root=$1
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
