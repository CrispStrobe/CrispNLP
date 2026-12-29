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
python "$src/standalone_data.py" runtime standalone
for option in "$@"; do
    if [[ $option == --retrained ]]; then
        python "$src/train_standalone.py" runtime standalone
        break
    fi
done
python "$src/standalone.py" runtime standalone ./crispnlp-tashkeel "$@"
