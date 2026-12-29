#!/usr/bin/env bash
set -euo pipefail
dest=${1:-runtime}
revision=544610f9f9f9fc82b0494baaa5ace335f9ac445e
mkdir "$dest"
git -C "$dest" init -q
git -C "$dest" remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C "$dest" sparse-checkout init --cone
git -C "$dest" sparse-checkout set src tools/arabic_nlp ggml examples/wasm-nlp
git -C "$dest" fetch --filter=blob:none --depth=1 origin "$revision"
git -C "$dest" checkout --detach "$revision"
git -C "$dest" submodule update --init --depth=1 ggml
