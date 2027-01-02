#!/usr/bin/env bash
set -euo pipefail
revision=544610f9f9f9fc82b0494baaa5ace335f9ac445e
git init -q runtime
git -C runtime remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C runtime sparse-checkout init --cone
git -C runtime sparse-checkout set src tools/diacritics ggml tests models docs/validation/nlp/vowels
git -C runtime fetch --filter=blob:none --depth=1 origin "$revision"
git -C runtime checkout --detach "$revision"
git -C runtime submodule update --init --depth=1 ggml
