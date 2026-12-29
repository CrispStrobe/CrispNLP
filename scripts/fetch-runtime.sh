#!/usr/bin/env bash
set -euo pipefail
dest=${1:-runtime}
revision=6f7a356886bf2ffa6eec7fc1075e5e873cb800bb
mkdir "$dest"
git -C "$dest" init -q
git -C "$dest" remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C "$dest" sparse-checkout init --cone
git -C "$dest" sparse-checkout set src tools/arabic_nlp ggml examples/wasm-nlp
git -C "$dest" fetch --filter=blob:none --depth=1 origin "$revision"
git -C "$dest" checkout --detach "$revision"
git -C "$dest" submodule update --init --depth=1 ggml
