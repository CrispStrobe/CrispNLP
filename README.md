# CrispNLP

A C++17 library and CLI for **Latin, Ancient Greek, Hebrew, Arabic and Persian**.
The [sentence explorer](https://crispstrobe.github.io/CrispEmbed/nlp/) shows
the underlying CrispEmbed pipeline. The native wrapper adds dictionary
candidates, a trainable lemmatizer and morphological tagger, contextual named entities,
noun chunks and CoNLL-U export.

**Experimental.** All five languages have a GGUF for tokenization, contextual
POS and coarse syntax. Entity supervision varies by checkpoint. All five languages
have optional corpus models. The [Latin, Persian and Arabic comparison](validation/corpora/README.md)
shows why the corpus matters. On Latin charters, POS reached 99.32%
and lemmas 98.32%. Getting POS, lemma and features right together reached
91.44% with the original split model and 93.52% with the
[optional contextual model](validation/context/README.md). The
[joint decoder](validation/joint/README.md) brings this to 93.65%
with exact feature accuracy of 95.04%. All are development results. The public
Arabic inflection model covers isolated paradigms. The separate
[Arabic news experiment](validation/padt/README.md) reaches 83.20% on
complete surface readings with a vocalized lemma ranker. See
[training and credits](TRAINING.md) before using any data.

[Development results](validation/README.md) include exact entity spans
for Arabic, Hebrew and Persian, and lemma and feature accuracy for Greek
and Hebrew. [Runtime compatibility](RUNTIME.md) covers the GGUF decoder.

The [native fallback results](validation/lemma/README.md) include 97.33%
explicit lemma accuracy on Koine Greek with CrispFolio and 95.37% on
Hebrew Knesset with expanded training data. Hebrew Wiki reached 92.19%
with expanded morphology. These are development results.

[Progress toward 95%](validation/accuracy/README.md) measures explicit
lemmas, complete grammatical readings and the effect of using Stanza
as an offline reference. [Next experiments](PLAN.md) cover all five
languages.

## Get started

Use Git, CMake 3.18+, a C++17 compiler, Bash, curl, gzip, jq and shasum. Run
these commands from a checkout of this repository. Large files stay local
in ignored directories. Once downloaded, analysis works offline.

```sh
scripts/fetch-runtime.sh
cmake -S . -B build -DCRISPNLP_EMBED_SOURCE="$PWD/runtime" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3 --target crispnlp-cli crisp-ar eval-crisp-ar document-test lemma-test entities-test lexicon-test crispnlp-lexicon crispnlp-prepare crispnlp-ner-data
ctest --test-dir build -R '^(document|lemma|entities|entity-data|exclude|corpora|context|joint|folds|selector|paradigm|clitics|words|lexicon)$' --output-on-failure
scripts/fetch.sh models
build/crispnlp analyze la --model inputs/la.gguf --entities data/entities.tsv 'Marcus in horto librum legit.'
```

| Language | Code | Try the base model |
| --- | --- | --- |
| Latin | `la` | [Latin](https://crispstrobe.github.io/CrispEmbed/nlp/#la) |
| Ancient Greek | `grc` | [Greek](https://crispstrobe.github.io/CrispEmbed/nlp/#grc) |
| Hebrew | `he` | [Hebrew](https://crispstrobe.github.io/CrispEmbed/nlp/#he) |
| Arabic | `ar` | [Arabic](https://crispstrobe.github.io/CrispEmbed/nlp/#ar) |
| Persian (Farsi) | `fa` | [Persian](https://crispstrobe.github.io/CrispEmbed/nlp/#fa) |

### Qurʾanic Arabic

Download `ar_v3_tafsir-mixed.gguf` from the [Tafsir Arabic model card](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/arabic-tafsir) into `inputs/`. Check the file against the published SHA-256, then pass it to the Arabic analyzer.

```sh
build/crispnlp analyze ar --model inputs/ar_v3_tafsir-mixed.gguf 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

The [evaluation](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-v3-tafsir/docs/validation/nlp/arabic-tafsir) measures coarse stem agreement on supplied words from reserved surahs. For modern Arabic, use the general Arabic model. [Try Qurʾanic Arabic in the browser](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir).

The optional contextual encoder scored 87.79% coarse agreement on the same pointed targets. Download the GGUF and its SHA-256 file from the [contextual model release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-tafsir-encoder) into `inputs/`.

```sh
(cd inputs && shasum -a 256 -c SHA256SUMS)
build/crispnlp analyze ar --model inputs/ar_v3_tafsir-encoder-mixed.gguf --format native 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

The [benchmark report](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-v3-tafsir-encoder/docs/validation/nlp/tafsir-encoder/README.md) defines the coarse categories and records the second training seed. The release includes the [offline sentence explorer](https://github.com/CrispStrobe/CrispEmbed/releases/download/crispnlp-v3-tafsir-encoder/CrispNLP-offline-tafsir-encoder.zip).

### Use fitted layers from a successful workflow

The [CrispNLP workflow](https://github.com/CrispStrobe/CrispNLP/actions/workflows/crispnlp.yml)
retains `experimental-layers` and `development-metrics` for successful runs.
To use the fitted layers without retraining, download the former for the
same source revision into an empty directory and verify the checksums.
This example uses GitHub CLI from the repository root.

```sh
gh run download RUN_ID -n experimental-layers -D out
(cd out && shasum -a 256 -c SHA256SUMS)
cat out/SOURCE
```

Keep the included credits with the layers. GGUF base models and
CrispFolio dictionaries are separate downloads.

### Expand Arabic and Hebrew clitics

One printed token can represent several grammatical words. An optional
C++ model predicts their ordered forms, POS tags, lemmas and features.
For example, Arabic `للبيت` can expand to `ل` and `البيت`. Restored
letters have no individual offsets in the original text.

For modern Hebrew, unpack the `hebrew-wiki-cc-by-sa` archive into
`wiki` and use the matching base GGUF.

```sh
build/crispnlp analyze he --model inputs/he.gguf --clitic-model wiki/he.clitics \
  --format expanded 'הוועדה התכנסה בבית.'
```

For Arabic news, follow the [separate PADT training recipe](TRAINING.md#arabic-and-hebrew-clitics)
before running this example. The public archives exclude its parameters.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --clitic-model out/local/ar.clitics \
  'وكتب رسالة للبيت.' | jq '.words'
```

Set `Config::clitic_model` in C++. The vector `doc.words[i]` holds
one or more analyses for printed token `i`. JSON exposes a flat
`words` array with zero-based `token` indices into `native.tokens`.
Use the parent for original start and end bytes. Surface readings,
entities, chunks and dependency indices keep their original meaning.

`--format expanded` emits CoNLL-U with multiword ranges, continuous
word IDs within each sentence and offsets on printed tokens only.
Word-level dependency columns are blank (`_`) because the parser
predicts surface heads. Use `--format conllu` for the original surface
analysis. Omit the model or set `CRISPNLP_CLITICS=0` to disable it.
See the [segmentation and reading results](validation/clitics/README.md).

### Refine word readings

Add `--word-model` to predict readings for unfamiliar words and
reconsider features such as case on the expanded sentence. The
printed tokens, chosen expansions and surface annotations stay fixed.

```sh
build/crispnlp analyze he --model inputs/he.gguf --clitic-model wiki/he.clitics \
  --word-model wiki/he.words --format expanded 'הוועדה התכנסה בבית.'
```

For Arabic, [train both files](TRAINING.md#word-readings) and add
`--word-model out/local/ar.words` to the Arabic example above.
Use `--word-backoff` to preserve complete dictionary readings.
The C++ options are `Config::word_model` and `Config::word_backoff`.
Set `CRISPNLP_WORDS=0` to keep just the clitic decoder. See the
[paired results](validation/words/README.md) for gains and losses.

For Arabic news, the optional [case model](TRAINING.md#arabic-case-correction)
adjusts case on words with an existing case value. Train it after
the full word model, then add `--case-model out/local/ar.case` to
`analyze`. In C++ set `Config::case_model`. Set `CRISPNLP_CASE=0`
to disable this pass. It requires the full word model and preserves
predicted numerals. No PADT weights ship in the public archives.

To compare another analyzer, `export-words` gives it the exact
predicted word sequence. `compare-words` scores the two outputs
together or lists disagreements with `--review`. See the [CLI
recipe](TRAINING.md#comparing-word-readings) and [Arabic and Hebrew
Stanza results](validation/peer/README.md).

### Add grammatical readings

```sh
scripts/fetch.sh training
scripts/train.sh
scripts/fetch.sh folio
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.morph \
  --inflections inputs/grc.folio --entities data/entities.tsv 'Ὁ παῖς γράφει.'
printf '%s\n' 'کتاب‌ها' 'می‌خوانم' | build/crispnlp analyze fa --lines \
  --model inputs/fa.gguf --morph out/fa.morph --format conllu
```

Use a model file matching the language. Without `--model`, the runtime
tokenizes and normalizes. Rules and dictionary lookup still work. Trained
morphology needs POS. Omit `--inflections` for Hebrew. Run `--help` for
diacritizer and Arabic Camel Morph options.

No argument after the options reads a whole document from stdin. With
`--lines`, the CLI keeps one model in memory, reads one document per line
and produces JSON Lines by default. Separate workers need separate analyzers.

### Use corpus-specific POS, lemma and morphology

The [corpus recipe](TRAINING.md#corpus-specific-models) builds all three
layers for each source. To use a successful workflow run, select its
matching source revision and download a separate archive. Read the
[attribution and license notes](data/CORPORA.md).

```sh
gh run download RUN_ID -n latin-persian-ud-cc-by-sa-4 -D ud
(cd ud && shasum -a 256 -c SHA256SUMS)
stem=ud/fa_perdt
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" --format conllu 'من هر روز کتاب می‌خوانم.'
```

Use `fa_seraji` for Seraji conventions and `la_llct` with language
`la` and `inputs/la.gguf` for Latin charters. Keep all three files from
the same fit. The Persian models lose accuracy when swapped.
The `arabic-unimorph-cc-by-sa-3` archive has `ar_ara` layers for
vocalized noun, adjective and verb paradigms. Keep the general Arabic
GGUF tags for running prose.

In C++, set `Config::pos_model` to the POS file. `doc.upos(i)` returns
the tag used for morphology, noun chunks and CoNLL-U. With the optional
tagger active, JSON includes `readings[i].upos`. The original tags,
dependency heads and entity analysis remain in `doc.native`. Omit
`--pos-model` or set `CRISPNLP_POS=0` to restore the prior behavior.

### Select POS, lemma and features together

For Persian PerDT, use the same archive and GGUF as above.

```sh
stem=ud/fa_perdt
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --joint-model "$stem.joint" --joint-retag --format conllu 'من هر روز کتاب می‌خوانم.'
```

With `--joint-retag`, the decoder replaces a reading only when it changes
POS or lemma. Omit that switch to use the whole chosen reading wherever
the model applies. The [paired audits](validation/joint/README.md) favor
the latter for Seraji. For Latin, Greek and Hebrew add `--joint-retag`
and `--joint-model` with `la_llct.joint`, `grc.joint` or `he.joint` to
the matching context setup below. Each file is in its context archive.

In C++, set `Config::joint_model` and optionally `Config::joint_retag`.
Look for `joint-form` or `joint-sequence` in the JSON reading source.
Unknown forms keep the earlier analysis with these files. Native output,
entity spans and dictionary candidates remain available. Omit the model
or set `CRISPNLP_JOINT=0` to restore the previous pipeline. See the
[training recipe](TRAINING.md#joint-readings) for custom models.

### Choose between Persian readings

The same Latin and Persian archive includes an experimental selector
for Seraji. It improves complete readings from 93.58% to 93.69% on
Seraji development text. Keep the PerDT example above for PerDT data.

```sh
stem=ud/fa_seraji
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --joint-model "$stem.joint" --selector-model "$stem.sel" \
  --format conllu 'من هر روز کتاب می‌خوانم.'
```

Set `Config::selector_model` with `Config::joint_model` and leave
`joint_retag` false. This selector chooses between the earlier prediction
and the joint decoder's choice. A separate experimental ranker can pick
another dictionary reading (`joint-ranked` in JSON). Set `CRISPNLP_SELECTOR=0` for full joint
replacement or `CRISPNLP_JOINT=0` to disable both. See the [paired
results and available readings](validation/selector/README.md) and
[training commands](TRAINING.md#choosing-among-readings).

### Predict features from the lemma

The optional [lemma-conditioned model](validation/paradigm/README.md)
raises joint accuracy from 88.77% to 90.43% on the Koine Greek
development panel. With `experimental-layers` unpacked into `out`
and the base GGUFs downloaded, run

```sh
scripts/fetch.sh folio
build/crispnlp analyze grc --model inputs/grc.gguf --pos-model out/grc-fit.pos \
  --morph out/grc.split.morph --lemma-model out/grc-fit.lemma \
  --inflections inputs/grc.folio --context-model out/grc.agree.ctx \
  --joint-model out/grc.joint --joint-retag \
  --paradigm-model out/grc.paradigm --paradigm-all 'Ὁ παῖς γράφει.'
```

For modern Hebrew, use the separate `hebrew-wiki-cc-by-sa` archive
unpacked into `wiki`. The default limits updates to unseen spellings.
This helped joint accuracy on both Hebrew panels, with a small decrease
in exact feature accuracy on Knesset.

```sh
build/crispnlp analyze he --model inputs/he.gguf --pos-model wiki/he-all.pos \
  --morph wiki/he.extended.morph --lemma-model wiki/he-all.lemma \
  --context-model wiki/he.ctx --joint-model wiki/he.joint --joint-retag \
  --paradigm-model wiki/he.paradigm 'הוועדה דנה בהצעה.'
```

Omit `--joint-retag` to reproduce the Wiki configuration. In C++ use
`Config::paradigm_model` and optionally `Config::paradigm_all`. The JSON
field `readings[i].feature_source` identifies where the model supplied
features. POS, lemma and their original provenance stay fixed. Set
`CRISPNLP_PARADIGM=0` to disable the layer. See the [training
recipe](TRAINING.md#morphology-from-the-predicted-lemma).

### Persian and Arabic morphology

On Persian development text, use `--paradigm-model "$stem.paradigm"`
with the Seraji selector example above. For PerDT, add both
`--paradigm-model "$stem.paradigm"` and `--paradigm-all` to the
PerDT joint example. Both models are in `latin-persian-ud-cc-by-sa-4`.
Keep the earlier Latin layer. The [comparisons](validation/inflections/README.md)
show why the preferred setting varies with the source.

For **isolated vocalized Arabic inflections**, the optional feature
model improves complete readings but loses exact feature bundles.
Omit the final model option if exact bundles are the priority.

```sh
gh run download RUN_ID -n arabic-unimorph-cc-by-sa-3 -D unimorph
(cd unimorph && shasum -a 256 -c SHA256SUMS)
stem=unimorph/ar_ara
build/crispnlp analyze ar --model inputs/ar.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --paradigm-model "$stem.paradigm" 'كَتَبُوا'
```

For running Arabic text, see the [news experiment](validation/padt/README.md)
and [optional training recipe](TRAINING.md#arabic-news).
The news models are excluded from the downloadable archives.

### Refine morphology in context

Use the Latin archive above for this example. The additional layer
selects a complete feature bundle after POS and lemma prediction.

```sh
stem=ud/la_llct
build/crispnlp analyze la --model inputs/la.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --context-model "$stem.wide.ctx" --format conllu 'in nomine domini'
```

In C++, set `config.context_model` before constructing the analyzer.
Read `doc.readings[i].feats`. Omit the option or set `CRISPNLP_CONTEXT=0`
to restore the original feature predictions. The
[training examples](TRAINING.md#contextual-morphology) cover custom data.
The additional models are experimental. In particular, Greek verb readings
lost accuracy even though the overall joint score improved.

| Archive | Optional file | Use with |
| --- | --- | --- |
| `latin-persian-ud-cc-by-sa-4` | `la_llct.wide.ctx` | Latin LLCT layers |
| `experimental-layers` | `grc.agree.ctx` | Greek split morphology, fitted POS and lemma, CrispFolio |
| `hebrew-wiki-cc-by-sa` | `he.ctx` | Expanded Hebrew morphology, POS and lemma |

For Persian, keep the split model. The same context experiments yielded
mixed results. For Arabic, only the local QuranMorph study had sentence
context. See the [paired results](validation/context/README.md).

### Use the experimental Greek and Hebrew models

The [split trainer](TRAINING.md#split-lemma-and-bundle-training) separates
the lemma decision from grammatical feature prediction. Use the
`*.split.morph` files from the hosted archive or run `scripts/split.sh`
after training above. Both versions use the same API.

```sh
build/crispnlp analyze he --model inputs/he.gguf --morph out/he.split.morph 'הוועדה דנה בהצעה.'
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.split.morph 'Ὁ παῖς γράφει.'
```

### Improve unfamiliar Greek and Hebrew forms

The optional C++ [lemma ranker](TRAINING.md#native-lemma-fallback)
uses the same five-language pipeline. The measured models cover Greek
and modern Hebrew. After downloading `experimental-layers` into `out`
and running `scripts/fetch.sh folio`, use the Greek model as follows.

```sh
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.split.morph \
  --lemma-model out/grc-fit.lemma --inflections inputs/grc.folio 'Ὁ παῖς γράφει.'
```

For Hebrew, use `out/he-plus.lemma` with `out/he.split.morph` for the
parliamentary training data alone. To include Wiki training data,
download the second archive from the same run and keep the
[included terms](data/HEBREW-WIKI.md) with the model files.

```sh
gh run download RUN_ID -n hebrew-wiki-cc-by-sa -D wiki
(cd wiki && shasum -a 256 -c SHA256SUMS)
cmp out/SOURCE wiki/SOURCE
build/crispnlp analyze he --model inputs/he.gguf --morph wiki/he.extended.morph \
  --lemma-model wiki/he-all.lemma 'הוועדה דנה בהצעה.'
```

In C++, set `config.lemma_model` before constructing the analyzer. The
new sources are `lemma-lexicon`, `lemma-inflection`, `lemma-edit` and
`lemma-copy`. Omit the option or set `CRISPNLP_LEMMA=0` for the previous
behavior. The base GGUF and browser demo are unchanged.

### Recognize names in context

After downloading the training inputs above, fit the optional entity
models for Arabic, Hebrew and Persian. The [entity recipe](TRAINING.md#contextual-named-entities)
also accepts your own labelled passages in any of the five languages.

```sh
scripts/fetch.sh ner
scripts/ner.sh
build/crispnlp analyze ar --model inputs/ar.gguf --entity-model out/ar.ner 'زار ابن سينا بغداد.'
```

The C++ equivalent is `config.entity_model = "out/ar.ner"` before creating
the analyzer. With this option the sequence model supplies the entity
spans. Phrase rules still override overlaps. Omit the option to use the
original GGUF predictions. The original spans always remain available in
`native.entities`.

### Read the result

- `native` contains the exact CrispEmbed document. Tokens have UTF-8 byte
  offsets, surface text, normalized text, POS, segmentation, relation and
  document-wide zero-based head. Each root points to itself.
- `readings[i]` corresponds to `native.tokens[i]`. It contains a lemma,
  a feature string, a source and zero or more dictionary candidates. An
  empty lemma means the analyzer abstained. A native lemma takes precedence.
- `entities` combines token-aligned model predictions with the
  [phrase rules](data/entities.tsv). Add tab-separated language, label and
  phrase rows. Matches stay in a sentence. The leftmost longest rule wins
  over overlapping predictions.
- `noun_chunks` groups nouns and proper names with contiguous directly
  attached determiners, adjectives and numerals. Spans use half-open token
  indices and byte offsets. These are heuristic base phrases.
- `--format conllu` exports one row per **surface** token. Heads become
  sentence-local and one-based, roots become zero and unknown values use
  underscores. Generic `other` becomes `dep`. Byte offsets remain document
  relative. Clitics do not become independent syntactic words.

### Read literal clitic tags

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --format components '📜 وكتب محمد بالقلم. فقرأ عمر الكتاب؟'
```

`--format components` emits a JSON array, or one array per input line with
`--lines`. In C++, call `doc.components()` for the same records. Each record
has a zero-based parent `token`, its original `text`, native `upos` and a
half-open UTF-8 byte interval `[start_byte, end_byte)`. These offsets count
bytes from the beginning of the input document, including punctuation and
spaces. Use the original text when slicing.

Arabic v3 and the optional Biblical Hebrew clitic model can supply
`segments` and parallel `segment_pos` in the native JSON. A token splits
only if every part has a tag and the pieces reproduce the original bytes
in order. All other tokens retain one record with the native surface tag.
Optional retagging and expanded word models do not change these native
records. Dependency heads still refer to the written tokens.

#### Use learned boundaries for Arabic or Hebrew

Pass `--learned-splits` with `--format components` and an active
`--clitic-model`. To reproduce the modern Hebrew model, use
`bash scripts/fetch.sh he-training`, `bash scripts/fetch.sh lemma`
and `bash scripts/fit_hebrew_splits.sh` after building the CLI and
`crispnlp-prepare`.

```sh
build/crispnlp analyze he --model inputs/he.gguf --clitic-model out/clitics/he.clitics \
  --format components --learned-splits 'הוועדה התכנסה בבית.'
```

For Arabic, the [screened research recipe](validation/learned-splits/README.md#reproduce)
fits a separate model under the PADT terms.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --clitic-model out/local/learned/ar.clitics \
  --format components --learned-splits --resolve-names 'وكتب محمد رسالة للبيت.'
```

In C++, set `cfg.clitic_model` before constructing the analyzer. Call
`doc.components(crispnlp::ComponentMode::LearnedSplits)` and optionally
combine it with Arabic modes using `|`. When the learned model changes
a split, every part must have a tag and the original bytes must match
exactly. Otherwise the native view stays in effect. Use `--format expanded`
to see restored spellings. The [paired checks](validation/learned-splits/README.md)
measure boundary changes and POS on the same reference components.

#### Calibrate component POS tags

A second, optional decision uses the contextual word tagger when it
disagrees with the general model on an identical span. Train it on
separate labelled calibration sentences using the [C++ recipe](TRAINING.md#component-pos-calibration).
The [evaluation](validation/component-pos/README.md) compares the same
boundaries before and after calibration.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --format components --learned-splits \
  --clitic-model out/local/learned/ar.clitics --component-pos out/local/learned/ar.component-pos \
  'وكتب محمد رسالة للبيت.'
```

In C++, set `cfg.component_pos_model` to the calibration file and
`cfg.clitic_model` to its matching clitic model before constructing
the analyzer. Request `crispnlp::ComponentMode::LearnedSplits` as above.
The component selector leaves written readings, parent indices, token
bytes, expanded words and dependency heads unchanged. Omit
`--component-pos` to keep the original tags on matching partitions.

#### Use the Arabic news classifier

The [direct POS training recipe](validation/news-pos/README.md#reproduce)
uses the IAHLT Arabic morphology corpus under CC BY-NC-SA 4.0. It produces
a separate research model. You can [pack it into one GGUF](validation/news-pos/README.md#single-file)
for offline C++ inference. The public general GGUF has no embedded news
classifier. Build the research file before running these commands.

```sh
build/crispnlp pack-news-pos ar inputs/ar.gguf out/news/ar.news-pos out/news/ar.news.gguf
build/crispnlp analyze ar --model out/news/ar.news.gguf --format components \
  --news-pos=embedded 'كتبت ليلى عن تونس.'
```

For separate files use `--model inputs/ar.gguf --news-pos out/news/ar.news-pos`.
Both forms preserve the component intervals. In C++ set
`cfg.embedded_news_pos = true` or assign `cfg.news_pos_model`, then use
`crispnlp::ComponentMode::ArabicNewsPos`. Omit the option for PADT.

| Arabic reference and settings | Before | With news POS |
| --- | ---: | ---: |
| Five IAHLT articles, POS accuracy on matching components | 87.53% | **94.71%** |
| PUD, joint component span and POS F1 | 74.27% | **80.18%** |
| PUD with built-in names and contextual tags, one GGUF | 82.08% | **83.13%** |
| PUD with union, learned splits, POS selection and contextual tags | 85.08% | **85.80%** |
| PADT, joint component span and POS F1 | 92.80% | **86.94%** |

IAHLT supplied 2,407 aligned labels. Only the 2,213 matching spans enter
the accuracy calculation. See [coverage, fixes and losses](validation/news-pos/README.md)
before choosing the annotation convention.

#### Repair component boundaries in the Arabic news model

The [boundary training recipe](validation/news-splits/README.md#reproduce)
builds a 15,776,992-byte research GGUF with the same IAHLT usage terms.
The decoder can join and separate components within unpointed words.
It preserves the original written tokens and leaves unchanged spans intact.

```sh
build/crispnlp analyze ar --model out/splits/ar.boundaries.gguf --format components \
  --news-pos=embedded --news-splits 'كتبت ليلى عن تونس.'
```

On the five IAHLT test articles this raised the share of all aligned labels
recovered with the right POS from 87.08% to **89.95%**. PUD joint F1 rose
from 80.18% to 82.55%. Adding `--resolve-names=per-loc-org --pud-tags=context`
raised the single-file PUD score to **85.44%**. Leave both news options off
for PADT, where the general GGUF scores higher.

In C++ load the new classifier with the same configuration as above and
request `crispnlp::ComponentMode::ArabicNewsSplits`. This includes the POS
corrections. Choose one splitter. The news splitter cannot be combined
with `--split-articles` or `--learned-splits`.

#### Calibrate Arabic news POS across articles

The [cross-fitting recipe](validation/news-crossfit/README.md#reproduce)
uses the same IAHLT research data and preserves the component boundaries
above. The new GGUF is 128 bytes larger. It uses the same runtime options.

```sh
build/crispnlp analyze ar --model out/crossfit/ar.crossfit.gguf --format components \
  --news-pos=embedded --news-splits 'كتبت ليلى عن تونس.'
```

On five IAHLT articles this recovered 2,184 of 2,407 aligned labels with
the correct POS (**90.74%**). Accuracy was **95.58%** on the 2,285
matching spans alone. For PUD add `--resolve-names=per-loc-org --pud-tags=context`
to reach **85.85%** joint span and POS F1. For PADT leave both news
options off. See the [transfer results](validation/news-crossfit/README.md#transfer-across-conventions)
for the regressions on PADT and modern passages.

#### Handle long sentences in all five languages

The component CLI and `analyzer.components(text)` can process a sentence
above the contextual model's 512-token limit. For JSON in C++, use
`analyzer.components_json(text)`. Both methods accept an optional
`ComponentMode` as the second argument.

Normal input uses one inference pass. On a length error the analyzer checks
the native sentence boundaries. It retries oversized sentences in windows
of up to 480 written tokens. It verifies the original token ranges before
returning document-wide parent indices and UTF-8 byte offsets. Tags near
a cut have less context. With `--lines`, each line starts a new document.

This recovery applies to component output only. Full syntax still requires
sentences that fit the model. A single overlong word can still fail.

#### Separate Arabic definite articles

For a tokenizer that treats the written article as a determiner, use

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --format components --split-articles '📜 وكتب محمد بالقلم. فقرأ عمر الكتاب؟'
```

The C++ equivalent is `doc.components(crispnlp::ComponentMode::ArabicArticles)`.
For example, the noun `الكتاب` becomes `ال` (`DET`) and `كتاب` (`NOUN`).
The extra component keeps the original parent. Its byte range includes
any vowel marks on the article. After a separately tagged preposition
`ل`, the rule can expose the contracted article as a single written `ل`.

This optional rule relies on the native tag. A name or an ambiguous initial
`ل` can trigger a false split. Keep the default for Arabic UD conventions.
The flag only applies to Arabic component output and leaves the native
segments, syntax and model weights unchanged. See the [paired evaluation](validation/articles/README.md).

#### Resolve unknown Arabic names

For a tagset that marks proper names with `PROPN`, try

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --format conllu --resolve-names 'سافر محمد من دمشق إلى بغداد.'
build/crispnlp analyze ar --model inputs/ar.gguf --format components --resolve-names 'سافر محمد من دمشق إلى بغداد.'
```

This optional view can change `X` to `PROPN` when the same model identifies
a person or place at the exact written token span. It preserves component
boundaries and requires no extra model. It ignores external entity rules
and keeps prepositions unchanged. A detected mention can still contain
a common noun. Leave the option off for sources that use `X` for names,
including much of Arabic PADT.

For one tag per written token use `--format conllu` or `--format json`.
In C++, set `cfg.resolve_names = true` before constructing the analyzer
and read `doc.upos(i)`. In JSON use `readings[i].upos` when present,
falling back to `native.tokens[i].pos`. A tag from `--pos-model` takes
precedence. Joint retagging can revise the reading later. Setting
`CRISPNLP_EXTENSIONS=0` disables the written reading override.

| Reference convention | CLI options | Exact span and POS F1 |
| --- | --- | ---: |
| PUD with attached clitics scored separately | `--format components --resolve-names` | 77.76% |
| IAHLT morphology with written words | `--format conllu --resolve-names` | 66.98% |
| PADT with written words and X for many names | `--format conllu` | 94.75% |

The [same-reference comparison](validation/surface-names/README.md#which-word-boundaries-match-the-reference)
shows why splitting helps PUD and hurts PADT. All IAHLT corrections
came from a single article. For independent annotation,
[restore the blank CrispFolio review files](validation/press/README.md).

In C++, pass `crispnlp::ComponentMode::ArabicNames` to `doc.components()`.
Use `ArabicArticlesAndNames` for the combination of `--split-articles`
and `--resolve-names`. The [paired results](validation/names/README.md)
show how the choice of tagset affects the scores.

#### Add contextual evidence for Arabic names

The [optional neural name model](validation/name-net/README.md) uses
the general Arabic GGUF. It can propose a proper name even when both
existing POS taggers miss it. Build the additional file using the
[standalone recipe](validation/name-net/README.md#reproduce).

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/name-net/ar.names --format conllu 'سافر محمد من دمشق إلى بغداد.'
```

In C++, set `cfg.name_model` before constructing the analyzer. Use
`cfg.resolve_names = true` for written readings or request
`doc.components(crispnlp::ComponentMode::ArabicNames)` for literal spans.
The general GGUF and this file suffice. Learned clitic splits remain
optional. The CLI requires `--resolve-names` with `--name-model`.

On PUD this raised component span and tag F1 from 77.76% to 78.21%
with the general model and from 79.46% to 79.94% with learned splits
and component POS selection. These results are exploratory. We used
the first PUD comparison to decide to preserve adjectives. On PADT
the extra classifier lowered F1 from 90.66% to 89.61%. Leave both
name options off for PADT, which assigns X to many names.

#### Include organization names

The general Arabic GGUF can also identify some organizations. The
following command accepts an exact native ORG span on an unknown
Arabic word, in addition to the usual person and location readings.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names=per-loc-org \
  --format components 'أعلنت مايكروسوفت عن المشروع.'
```

For C++ written readings set `cfg.include_organizations = true`. This
also enables people and locations. For literal components use
`doc.components(crispnlp::ComponentMode::ArabicNamesWithOrganizations)`.

The [paired model](validation/name-pair/README.md) provides another option
when the native entity detector misses a name. The same `--name-model`
flag accepts a single network, a pair or the union below. The pair uses a broader
classifier only for unknown words and retains the original noun classifier.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/name-pair/ar.pair.names --format conllu 'أعلنت مايكروسوفت عن المشروع.'
```

With `--pud-tags`, the built-in organization option raised Arabic PUD
component F1 from 80.45% to **80.82%** using just the GGUF. With learned
splits and POS selection, replacing the first classifier with the pair
raised PUD component F1 from 82.87% to **83.68%**. Leave name resolution
off on PADT. On [classical and modern passages](validation/passage-pos/README.md),
the pair worked best with PUD tags off. The gains were concentrated in
classical texts.

#### Combine Arabic name classifiers for unknown words

The [optional union model](validation/union-names/README.md) keeps the
original noun classifier and accepts an unknown word as a name when
either of two classifiers recognizes it. Build the 7.52 MB file using
the [training recipe](validation/union-names/README.md#reproduce).
The GGUF and default predictions are unchanged.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/combined/ar.union.names --format components 'كتبت ليلى عن تونس.'
```

With learned splits, POS selection and `--pud-tags=context`, the union
raised Arabic PUD component span and POS F1 from 84.96% to **85.08%**.
It gained nine correct classical components and none on modern
Al-Ansari passages with PUD tags off. It lost 29 on PADT relative to
the pair. Leave name resolution off for PADT.

The [calibration study](validation/projectable-names/README.md) explains
the C++ trainer's optional `--projectable` flag. The larger training
sample hurt common noun decisions, so the union uses it only for X.

#### Use Arabic PUD tag conventions

Use `--pud-tags` when your reference treats demonstratives and relatives
such as هذا and الذي as pronouns. This option also handles selected
quantifiers, auxiliaries and particles. It needs only the general GGUF.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --pud-tags --format conllu 'هذا هو الكتاب الذي قرأته هذه الطالبة.'
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names --pud-tags --format components 'قد كان كل طالب يقرأ.'
```

With built-in name resolution, adding `--pud-tags` raised PUD component
span and POS F1 from 77.76% to **80.45%**. With the optional neural
name classifier, learned splits and component POS selection, it raised
F1 from 79.94% to **82.87%**. The rule design used the published PUD
tag inventories and previously observed errors. On PADT keep both
`--pud-tags` and `--resolve-names` off.

For written POS, set `cfg.pud_tags = true` in C++ before constructing
the analyzer. Read `doc.upos(i)` or use the JSON or CoNLL-U CLI.
For component POS, use `doc.components(crispnlp::ComponentMode::ArabicPudTags)`.
Combine modes with `|`. The [rules and paired measurements](validation/pud-tags/README.md)
describe the annotation differences and limitations.

#### Use context for Arabic nominal readings

`--nominal-context` handles some adjectives used as nouns and selected
adverbial expressions. For example, it can read عام before a year as
an adverbial while preserving the nominal reading after إلى. It leaves
the native GGUF model and token boundaries unchanged.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --nominal-context --format conllu 'كان في المدينة عام ٢٠١٧.'
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names=per-loc-org --pud-tags=context --format components 'عاد من السفر عام 2017.'
```

`--pud-tags=context` combines `--pud-tags` and `--nominal-context`.
It also preserves a verbal reading of كان and related forms before
a preposition or هناك. The [paired comparisons](validation/nominal-context/README.md)
show how strongly the annotation scheme affects this choice. With
built-in organization names the combined setting raised PUD component
span and POS F1 from 80.82% to **82.08%**. With the paired name model,
learned splits and POS selection it rose from 83.68% to **84.96%**.
The rules used earlier PUD and PADT diagnostics. Keep both options
off for PADT. On Al-Ansari passages with built-in names and PUD tags off,
`--nominal-context` raised classical POS accuracy on matching components
from 80.15% to 80.45%. Modern accuracy fell from 84.78% to 84.72%.

In C++, set `cfg.nominal_context = true` for written readings and
also set `cfg.pud_tags = true` for the combined setting. For literal
components use `crispnlp::ComponentMode::ArabicNominalContext` or
`crispnlp::ComponentMode::ArabicPudContext`.

#### Read selected time and place expressions as nouns

For an Arabic annotation scheme that treats a word such as `قبل` in
`قبل الفجر` as a noun, use the optional nominal reading.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --format components --nominal-adverbs 'وصلنا قبل الفجر.'
```

The rule applies to 30 spellings tagged `ADP`. It keeps primary prepositions
such as `في` and `على` unchanged. Keep it off for Arabic UD. See the
[paired comparison](validation/nominals/README.md) for the tradeoffs.

The three options are independent. In C++ combine them with `|`.

```cpp
using crispnlp::ComponentMode;
auto view = ComponentMode::ArabicArticles | ComponentMode::ArabicNames |
            ComponentMode::ArabicNominalAdverbs;
auto parts = analyzer.components(text, view);
```

### Embed in a C++ application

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


## General Hebrew with vowel points

The pinned runtime uses bare Hebrew spelling internally and preserves the original marks and UTF-8 token ranges in native JSON. Build with the current runtime pin and analyze pointed text with the standard Hebrew model. [Benchmark and controls](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/validation/nlp/hebrew-clitics/README.md#pointed-input-in-general-hebrew)

```sh
build/crispnlp analyze he --model inputs/he.gguf --format native 'הַשַּׁעַר הָרִאשׁוֹן בְּבֵאוּר הַתְּשׁוּבָה'
```

## Biblical Hebrew

Fetch the 31-book model and pass it to the Hebrew analyzer. The pinned runtime preserves vowel points, cantillation and byte offsets in the output. It skips cantillation in POS inference and recognizes standalone Hebrew verse separators.

```sh
scripts/fetch.sh he-biblical-library
build/crispnlp analyze he --model inputs/he-biblical-library.gguf --format native 'וַיְהִ֗י ׀ דְבַר־יְהוָה֙ אֶל־יוֹנָ֣ה׃'
```

The released Q8 file reaches 92.61% on pointed and 91.00% on unpointed words from five held-out books. The evaluation covers eight projected stem classes with supplied word boundaries. [Training, corpus credits and evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew/docs/validation/nlp/hebrew-library/README.md) · [Browser example](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-library)


The optional dictionary-assisted model adds STEPBible headwords and raises pointed agreement to 93.69% on the five-book panel. It uses the same Q8 neural tensors as the 31-book model.

```sh
scripts/fetch.sh he-biblical-library-names
build/crispnlp analyze he --model inputs/he-biblical-library-names.gguf --format native 'וַיֹּאמֶר לִמְהוּמָן בִּזְּתָא חַרְבוֹנָא בִּגְתָא וַאֲבַגְתָא'
```

[Dictionary credits and benchmark](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-names/docs/validation/nlp/hebrew-names/README.md)


The expanded Biblical Hebrew model adds supervision for particles, participles and other morphology. On the same 12,037 pointed words from five held-out books, the expanded POS score rises from 80.12% to 93.68%.

```sh
scripts/fetch.sh he-biblical-expanded
build/crispnlp analyze he --model inputs/he-biblical-expanded.gguf --format native 'וְלֹא שָׁמַע אֶל דְּבַר יְהוָה'
```

[Training, benchmark and credits](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-expanded/docs/validation/nlp/hebrew-expanded/README.md)


The Biblical Hebrew clitic model assigns parts of speech to literal segments of written words. The native JSON adds `segment_pos` alongside `segments` for split words. The offsets for the written word are half-open UTF-8 bytes. The segment strings join to the source spelling, including cantillation.

```sh
scripts/fetch.sh he-biblical-clitics
build/crispnlp analyze he --model inputs/he-biblical-clitics.gguf --format native 'וַיְהִ֗י וְלֹא שָׁמַע אֶל דְּבַר יְהוָה'
```

[Training, benchmark and credits](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-clitics/docs/validation/nlp/hebrew-clitics/README.md)

## How this uses CrispEmbed

The [runtime checkout](scripts/fetch-runtime.sh) pins
[CrispEmbed 5bee95b1](https://github.com/CrispStrobe/CrispEmbed/tree/5bee95b197fecd00488804545d30c8d353e16768)
and its ggml submodule. CMake builds the standalone `tools/arabic_nlp`
target `crisparabic`. Despite the historical name it supports all five
languages. The wrapper calls [Pipeline::process](https://github.com/CrispStrobe/CrispEmbed/blob/5bee95b197fecd00488804545d30c8d353e16768/src/nlp/pipeline.h)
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

[Reproduction and credits](TRAINING.md) · [Open work](PLAN.md) ·
[Hosted checks](https://github.com/CrispStrobe/CrispNLP/actions)

## Offline lexical lookup

See [LEXICON.md](LEXICON.md) for the model-free C++ lexical service, pinned
Arabic ChainBank conversion, provenance and licence-tier policy. It is
independent of neural document analysis and returns multiple lexical readings.

## Sentence experiments

[New CrispFolio inputs and measured effects](validation/sentence/README.md)
cover all five languages. The [training recipe](experiments/README.md)
includes a second inflection dictionary, training-only lemma correction,
a paired Arabic comparison and standalone C++ GGUF decoders.

### Arabic vowel restoration on eight classical works

The public [Crisp Tashkeel pilot](https://huggingface.co/cstr/CrispTashkeel-GGUF)
and [Ichkil Q8](https://huggingface.co/cstr/ichkil-GGUF) can run offline.
The CrispNLP results below require additional research weights.
Every mark, bare position and ending on a scored word must agree with the edition.

| System | Fixed settings, 19,842 words | Same-edition calibration, 15,998 words |
|---|---:|---:|
| Independent GRU alone | 77.12% | 77.35% |
| [GRU with fitted embeddings](validation/sentence/standalone/README.md#fitting-the-gru-to-an-edition) | 78.17% | 81.92% |
| [GRU with fitted output alone](validation/sentence/standalone/README.md#fitting-the-output-layer) | 78.88% | 83.66% |
| [GRU with embeddings and fitted output](validation/sentence/standalone/README.md#fitting-embeddings-before-the-output-layer) | 78.23% | 83.95% |
| [Single GRU with C++ calibration](validation/sentence/standalone/README.md#calibrating-one-gguf-in-c) | — | 84.01% |
| Single GRU with fitted embeddings and refitted profile | — | 84.85% |
| [Two independent Q8s with context](validation/sentence/standalone/README.md#source-conditioned-gru) | 80.05% | 84.89% |
| Independent pair with learned weights | 80.07% | 85.62% |
| Independent pair with letter offsets | 79.07% | 86.35% |
| [Independent pair with repeated words](validation/sentence/standalone/README.md#evidence-from-repeated-words) | 80.21% | 86.61% |
| Independent pair with fitted embeddings and frozen profile | 79.26% | 86.90% |
| Original Ichkil Q8 | 84.07% | 88.05% |
| [Adapted Ichkil with separate ending weights](validation/sentence/standalone/README.md#separate-word-ending-weights) | 85.15% | 89.55% |
| Adapted reader with learned weights | 85.42% | 89.20% |
| Adapted reader with letter offsets | 83.31% | 90.16% |
| Adapted reader with fitted embeddings and frozen profile | 84.64% | 90.45% |
| [Adapted reader with fitted output and cross-fitted profile](validation/sentence/standalone/README.md#which-profile-to-use) | — | 90.47% |

Without any labels from the scored editions, the [shared output fit](validation/sentence/standalone/README.md#one-fixed-gguf-without-a-target-edition-sample)
improved the single Q8 by 349 words. It gained 865 across seven works and
lost 516 on al-Maghāzī. A separate export from the calibration reports
reproduced the 7,665,056-byte model exactly.

With 3,844 labels, fitting the GRU output layer gained 1,009 exact words
across eight wins without a separate profile. Reusing the original profile
after that change cost 516 matches against the original profiled reader.
Updating the embeddings before fitting the output added 47 matches without
a profile. For a single model with a profile, fitted embeddings alone
still scored highest.
The new Ichkil-derived combination gained just four words over the earlier
embedding result. Of its 387-word lead over matched Ichkil, 313 came from
one work, al-Maghāzī. The editions lack independent review.

For one model, [`fit-solo` and `--solo`](experiments/README.md#calibrating-one-gguf-in-c)
fit and apply a small profile entirely in C++. That gained 1,065 exact
words across eight wins on the original GRU. Updating its embeddings
offline and refitting the profile gained another 135. The dashes indicate
settings tested only with a sample from the target edition.

The [edition experiment](experiments/README.md#fitting-the-gru-to-a-pointed-sample)
improved the single GRU by 731 exact words with same-edition labels, winning
all eight works. The unmodified single GRU uses no labels. With one shared
fit the single model gained 207 words, but both combinations regressed.
The frozen profiles use the previous weights and edits from the corresponding
test, with only the GRU replaced.

With fitted embeddings and a frozen profile, the independent pair gained 46
matches over its [repeated-word baseline](validation/sentence/standalone/README.md#evidence-from-repeated-words)
and still trailed Ichkil by 185. See the [refitted profiles and separate excerpt](validation/sentence/standalone/README.md#fitting-the-gru-to-an-edition).

### Earlier Arabic reports and protected volumes

The [standalone Arabic model](validation/sentence/standalone/README.md)
can run a [compact pair of Q8 models](experiments/README.md#compact-arabic-model).
The pilot chooses which letters need marks and the second model revises
vowel choices. The pair reached [88.35% exact words](validation/sentence/standalone/README.md#compact-two-pass-model)
on 259 development reports. With [optional vowel spelling](experiments/README.md#vowel-spelling-and-score-comparisons)
it reached 88.76% on that panel and [62.03% on two held-out volumes](validation/sentence/standalone/README.md#held-out-volumes).
A [single mixed-supervision Q8 file](validation/sentence/standalone/README.md#mixing-placement-supervision-inside-words)
reached 19,226/21,601 with standard spelling and
[19,250/21,601 (89.12%)](validation/sentence/standalone/README.md#optional-fatḥatan-on-final-alif)
with an optional rule for final alif. [Conditional vowel training](validation/sentence/standalone/README.md#choosing-among-nonempty-marks)
reached 19,264 and 19,275 (89.23%) across two seeds with the same rule.
Both gains are uncertain and these results come from familiar development reports.
See the [single-file commands](experiments/README.md#cpu-spelling-and-checkpoint-averaging).
The [word encoder and complete-reading ranker](experiments/README.md#word-context-in-the-native-decoder)
train with Python and run in C++ without Ichkil. Existing defaults remain in effect.

A separate [one-file adaptation of Ichkil](experiments/README.md#adapting-ichkil-for-one-file-arabic-inference)
reached [92.20% exact words](validation/sentence/standalone/README.md#arabic-domain-adaptation)
against 91.58% for Ichkil under identical spelling rules on the 259 reports.
On [two complete protected volumes](validation/sentence/standalone/README.md#complete-protected-volumes)
the matched gain from 65.57% to 65.64% remained uncertain. This optional model uses
Ichkil-derived weights and runs through the native C++ restorer.

The [wider standalone student](validation/sentence/standalone/README.md#native-student-results)
trained on 2,266,466 words. It gained 51 exact words on the selection
panel but lost 63 on the 259 reports. The previous conditional model
remains the stronger independent option on those reports.

An optional [C++ whole-word ranker](experiments/README.md#ranking-complete-readings-from-three-vowel-choices)
improved the independent conditional model from 89.23% to
[89.51% on the 259 reports](validation/sentence/standalone/README.md#independent-model).
It adds a 13.1 MB file and requires no teacher. The separate
[Ichkil-derived model](validation/sentence/standalone/README.md#ranking-the-adapted-reader)
gained only five words with ranking. [Changing the cost of editing endings](validation/sentence/standalone/README.md#smaller-tables-and-separate-edit-costs)
gave the independent model 89.57%. The gain over 89.51% remains uncertain.
A 2.67 MB ranker reached 89.38%. The [direct comparison with Ichkil](validation/sentence/standalone/README.md#direct-comparison-with-ichkil)
puts the independent full ranker 433 words behind and the adapted full ranker
139 words ahead on this panel. Both single-file defaults remain unchanged.

A [neural context scorer](validation/sentence/standalone/README.md#learning-context-for-competing-readings)
raised the independent result to **89.62%**. Its ten-word gain came entirely
from *Kāmil* and the paired interval touches zero. The adapted model selected
zero weight for this scorer.

The [shared mark network](validation/sentence/standalone/README.md#scores-by-training-support)
recovered 136 errors that the earlier context scorer could never fix. The full
independent system reached **89.76%** with 25.22 MB of model files on the
same 259 reports. The [compact option](experiments/README.md#using-the-mark-network-without-a-count-table)
reached **89.58%** with 9.77 MB. Both improved on the independent Q8 model
alone. The full system still trails original Ichkil by 392 words. The adapted
model selected zero weight for the new scorer.

[Confidence checks and joint fitting](validation/sentence/standalone/README.md#checking-confidence-before-a-vowel-edit)
did not improve exact words on the 259 reports. The full and compact results
above use the original pattern scores without a confidence threshold.
