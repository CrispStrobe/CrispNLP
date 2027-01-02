#!/usr/bin/env bash
# From the experiment directory containing the pinned runtime checkout.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cmake -S runtime/tools/diacritics -B diacritics -DCMAKE_BUILD_TYPE=Release
cmake --build diacritics --parallel 2 --target crispembed-diacritizer
g++ -std=c++17 -O3 -Wall -Wextra -Iruntime/src "$src/standalone.cpp" \
    -Ldiacritics -lcrispembed-diacritizer -Wl,-rpath,"$PWD/diacritics" -o crispnlp-tashkeel
if [[ ${1:-} == --build-only ]]; then
    exit 0
fi
python "$src/test_standalone.py" ./crispnlp-tashkeel
data=standalone
screen=()
options=()
retrain=0
for option in "$@"; do
    case "$option" in
        --spans) screen=(--spans); data=standalone-spans ;;
        --retrained) options+=("$option"); retrain=1 ;;
        --patterns|--network) options+=("$option") ;;
        *) echo "Unknown option $option" >&2; exit 2 ;;
    esac
done
python "$src/standalone_data.py" runtime "$data" "${screen[@]}"
if ((retrain)); then
    python "$src/train_standalone.py" runtime "$data"
fi
python "$src/standalone.py" runtime "$data" ./crispnlp-tashkeel "${options[@]}"
