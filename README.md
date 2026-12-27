# CrispNLP

A C++17 library and CLI for Latin, Ancient Greek, Hebrew, Arabic and Persian.
The [sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/) runs
the underlying CrispEmbed models in the browser. The native wrapper adds
lemma and morphology prediction, optional CrispFolio dictionaries, phrase
entities, noun chunks and CoNLL-U export.

```sh
scripts/fetch-runtime.sh
cmake -S . -B build -DCRISPNLP_EMBED_SOURCE="$PWD/runtime" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3 --target crispnlp-cli crisp-ar document-test
ctest --test-dir build -R '^document$' --output-on-failure
scripts/fetch.sh models
build/crispnlp analyze la --model inputs/la.gguf --entities data/entities.tsv 'Marcus in horto librum legit.'
```

[Model credits](https://huggingface.co/cstr/CrispNLP-GGUF) apply separately from the MIT code.
The optional inflection tables credit the English Wiktionary contributors,
Wiktextract (Tatu Ylonen, LREC 2022), kaikki.org and CrispFolio, CC BY-SA 4.0.
Hebrew supervision comes from IAHLT Knesset and its contributors. Greek
supervision comes from SBLGNT and MACULA Greek, CC BY 4.0. No datasets or
weights ship in this source tree.
