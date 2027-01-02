# Reading native output and integrating the C++ library

[Project overview](../../README.md) · [Guide index](README.md)

## Read the result

- `native` contains the exact CrispEmbed document. Tokens have UTF-8 byte
  offsets, surface text, normalized text, POS, segmentation, relation and
  document-wide zero-based head. Each root points to itself.
- `readings[i]` corresponds to `native.tokens[i]`. It contains a lemma,
  a feature string, a source and zero or more dictionary candidates. An
  empty lemma means the analyzer abstained. A native lemma takes precedence.
- `entities` combines token-aligned model predictions with the
  [phrase rules](../../data/entities.tsv). Add tab-separated language, label and
  phrase rows. Matches stay in a sentence. The leftmost longest rule wins
  over overlapping predictions.
- `noun_chunks` groups nouns and proper names with contiguous directly
  attached determiners, adjectives and numerals. Spans use half-open token
  indices and byte offsets. These are heuristic base phrases.
- `--format conllu` exports one row per **surface** token. Heads become
  sentence-local and one-based, roots become zero and unknown values use
  underscores. Generic `other` becomes `dep`. Byte offsets remain document
  relative. Clitics do not become independent syntactic words.

## Embed in a C++ application

Add this checkout with CMake `add_subdirectory` and link to target
`crispnlp`. Set `CRISPNLP_EMBED_SOURCE` to the absolute runtime directory.

```cpp
#include <crispnlp/document.h>
#include <iostream>

int main() {
    crispnlp::Config config;
    config.runtime.language = "he";
    config.runtime.model = "inputs/he.gguf";
    config.morphology = "out/he.morph";
    crispnlp::Analyzer analyzer(config);
    auto doc = analyzer.process("הוועדה דנה בהצעה.");
    for (size_t i = 0; i < doc.native.tokens.size(); ++i) {
        const auto &word = doc.native.tokens[i];
        std::cout << word.text << " " << doc.upos(i) << " "
                  << doc.readings[i].lemma << " " << doc.readings[i].feats << "\n";
        for (auto child : doc.children[i])
            std::cout << "  " << doc.native.tokens[child].text << "\n";
    }
}
```

## How this uses CrispEmbed

The [runtime checkout](../../scripts/fetch-runtime.sh) pins
[CrispEmbed 7b2febb5](https://github.com/CrispStrobe/CrispEmbed/tree/7b2febb5ba716a91116e9480ad480642bbfd7784)
and its ggml submodule. CMake builds the standalone `tools/arabic_nlp`
target `crisparabic`. Despite the historical name it supports all five
languages. The wrapper calls [Pipeline::process](https://github.com/CrispStrobe/CrispEmbed/blob/7b2febb5ba716a91116e9480ad480642bbfd7784/src/nlp/pipeline.h)
in-process. It keeps the original document intact. No subprocess, Python
interpreter or HTTP server is needed for inference or training.

The following commands request the same underlying result.

```sh
build/runtime/crisp-ar --language ar --model inputs/ar.gguf 'أين الكتاب؟'
build/crispnlp analyze ar --model inputs/ar.gguf --format native 'أين الكتاب؟'
```

A full NLP-enabled CrispEmbed build can instead run
`crispembed --nlp ar nlp-ar-v3-continued 'أين الكتاب؟'`. Registry
aliases belong to the full executable. Its optional encoder and external
NER require that full build. The browser worker uses the published
[WASM release](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-wasm-v3-hebrew-pointed)
through `crispembed_nlp_init`, `crispembed_arabic_process` and
`crispembed_arabic_free`. It does not load this wrapper's additions.
Existing desktop consumers can keep their `crisp-ar` executable and flags.

Set `CRISPNLP_EXTENSIONS=0` to disable the optional morphology, dictionary,
sequence, phrase and chunk processing. `CRISPEMBED_ARABIC_NLP=0` disables the
underlying document pipeline. Both accept false, off and no as well.

[Reproduction and credits](../../TRAINING.md) · [Open work](../../PLAN.md) ·
[Hosted checks](https://github.com/CrispStrobe/CrispNLP/actions)
