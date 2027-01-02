# CrispNLP

CrispNLP is a C++17 library and command-line program for Latin, Ancient Greek, Hebrew, Arabic and Persian. It uses [CrispEmbed](https://github.com/CrispStrobe/CrispEmbed) for tokenisation, contextual word classes and dependency analysis. The native wrapper can add dictionary candidates, lemmas, morphological features, named entities and noun phrases. The analyses are experimental.

[Try a sentence](https://crispstrobe.github.io/CrispEmbed/nlp/) · [Model cards](https://huggingface.co/cstr/CrispNLP-GGUF) · [Guides](docs/guides/README.md) · [Training and sources](TRAINING.md)

## Read a first sentence

In the [Latin explorer](https://crispstrobe.github.io/CrispEmbed/nlp/#la), examine *Marcus in horto librum legit.* Select *librum* and follow the proposed dependency to its head. Would a different word order change your analysis? Compare the model's reading with your own before inspecting a dictionary entry.

The explorer shows the underlying pipeline. The [native output guide](docs/guides/reading.md) explains the additional fields produced by the wrapper. For a passage inside an edition, try the [Arabic exercise in CrispFolio](https://github.com/CrispStrobe/CrispFolio/blob/main/docs/TRY_IT.md#2-arabic-syntax).

| Language | Code | Try the base model |
| --- | --- | --- |
| Latin | `la` | [Latin](https://crispstrobe.github.io/CrispEmbed/nlp/#la) |
| Ancient Greek | `grc` | [Greek](https://crispstrobe.github.io/CrispEmbed/nlp/#grc) |
| Hebrew | `he` | [Hebrew](https://crispstrobe.github.io/CrispEmbed/nlp/#he) |
| Arabic | `ar` | [Arabic](https://crispstrobe.github.io/CrispEmbed/nlp/#ar) |
| Persian (Farsi) | `fa` | [Persian](https://crispstrobe.github.io/CrispEmbed/nlp/#fa) |

## Get started

Use Git, CMake 3.18+, a C++17 compiler, Bash, curl, gzip, jq and shasum. Run
these commands from a checkout of this repository. Large files stay local
in ignored directories. Once downloaded, analysis works offline.

```sh
scripts/fetch-runtime.sh
cmake -S . -B build -DCRISPNLP_EMBED_SOURCE="$PWD/runtime" -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 3 --target crispnlp-cli crisp-ar document-test lemma-test entities-test lexicon-test crispnlp-lexicon crispnlp-prepare crispnlp-ner-data
ctest --test-dir build -R '^(document|lemma|entities|entity-data|exclude|corpora|context|joint|folds|selector|paradigm|clitics|words|lexicon)$' --output-on-failure
scripts/fetch.sh models
build/crispnlp analyze la --model inputs/la.gguf --entities data/entities.tsv 'Marcus in horto librum legit.'
```

For an exchange file, use the same input with the CoNLL-U output option.

```sh
build/crispnlp analyze la --model inputs/la.gguf --entities data/entities.tsv --format conllu 'Marcus in horto librum legit.'
```

Check the indexing convention when comparing the two outputs.

| Field | Native document | CoNLL-U export |
|---|---|---|
| Head index | Zero-based across the document | One-based within a sentence |
| Root | Points to itself | Head 0 |
| Segmentation | A written word can carry several components | One row per surface token |

An empty lemma in `readings` means the analyser abstained. Character offsets in the original document are measured in UTF-8 bytes. Keep the original text when reviewing Arabic or Hebrew marks.

## Choose a model and evaluate it

| Material | Starting point | Question for review |
|---|---|---|
| Latin charters | [LLCT results](validation/corpora/README.md) | Does a correct tag also have the right lemma and features? |
| Ancient Greek | [Inflection and unfamiliar forms](docs/guides/layers.md#improve-unfamiliar-greek-and-hebrew-forms) | How often does the system abstain on a new author? |
| General and Biblical Hebrew | [Pointed input and clitics](docs/guides/languages.md#general-hebrew-with-vowel-points) | Do the predicted components recover the written form? |
| Arabic | [Qurʾanic Arabic](docs/guides/languages.md) · [News](validation/padt/README.md) | Does the training register match the passage? |
| Persian | [Seraji and PerDT](validation/corpora/README.md) | Are tokenisation and feature conventions comparable? |

On the Latin LLCT development panel, the original split model reached 99.32% for POS and 91.44% for POS, lemma and features jointly. The two measures answer different questions. See [development results](docs/guides/evaluation.md), [training and split policy](TRAINING.md) and [runtime compatibility](RUNTIME.md) before citing a figure.

## Further work

- [Fitted layers](docs/guides/layers.md) covers corpus-specific analysis, contextual refinements and entity recognition.
- [Native integration](docs/guides/reading.md) explains the pinned runtime and embedding the library in C++.
- [Version history](HISTORY.md) · [Open work](PLAN.md) · [Licence](LICENSE)

## Offline lexical lookup

See [LEXICON.md](LEXICON.md) for the model-free C++ lexical service, pinned
Arabic ChainBank conversion, provenance and licence-tier policy. It is
independent of neural document analysis and returns multiple lexical readings.

## Earlier section links

<details>
<summary>Find a procedure in the detailed guides</summary>

<a id="qurʾanic-arabic"></a>

- [Qurʾanic Arabic](docs/guides/languages.md#qurʾanic-arabic)

<a id="use-fitted-layers-from-a-successful-workflow"></a>

- [Use fitted layers from a successful workflow](docs/guides/layers.md#use-fitted-layers-from-a-successful-workflow)

<a id="expand-arabic-and-hebrew-clitics"></a>

- [Expand Arabic and Hebrew clitics](docs/guides/languages.md#expand-arabic-and-hebrew-clitics)

<a id="refine-word-readings"></a>

- [Refine word readings](docs/guides/layers.md#refine-word-readings)

<a id="add-grammatical-readings"></a>

- [Add grammatical readings](docs/guides/layers.md#add-grammatical-readings)

<a id="use-corpus-specific-pos-lemma-and-morphology"></a>

- [Use corpus-specific POS, lemma and morphology](docs/guides/layers.md#use-corpus-specific-pos-lemma-and-morphology)

<a id="select-pos-lemma-and-features-together"></a>

- [Select POS, lemma and features together](docs/guides/layers.md#select-pos-lemma-and-features-together)

<a id="choose-between-persian-readings"></a>

- [Choose between Persian readings](docs/guides/layers.md#choose-between-persian-readings)

<a id="predict-features-from-the-lemma"></a>

- [Predict features from the lemma](docs/guides/layers.md#predict-features-from-the-lemma)

<a id="persian-and-arabic-morphology"></a>

- [Persian and Arabic morphology](docs/guides/layers.md#persian-and-arabic-morphology)

<a id="refine-morphology-in-context"></a>

- [Refine morphology in context](docs/guides/layers.md#refine-morphology-in-context)

<a id="use-the-experimental-greek-and-hebrew-models"></a>

- [Use the experimental Greek and Hebrew models](docs/guides/layers.md#use-the-experimental-greek-and-hebrew-models)

<a id="improve-unfamiliar-greek-and-hebrew-forms"></a>

- [Improve unfamiliar Greek and Hebrew forms](docs/guides/layers.md#improve-unfamiliar-greek-and-hebrew-forms)

<a id="recognize-names-in-context"></a>

- [Recognize names in context](docs/guides/layers.md#recognize-names-in-context)

<a id="read-the-result"></a>

- [Read the result](docs/guides/reading.md#read-the-result)

<a id="embed-in-a-c-application"></a>

- [Embed in a C++ application](docs/guides/reading.md#embed-in-a-c-application)

<a id="general-hebrew-with-vowel-points"></a>

- [General Hebrew with vowel points](docs/guides/languages.md#general-hebrew-with-vowel-points)

<a id="biblical-hebrew"></a>

- [Biblical Hebrew](docs/guides/languages.md#biblical-hebrew)

<a id="how-this-uses-crispembed"></a>

- [How this uses CrispEmbed](docs/guides/reading.md#how-this-uses-crispembed)

</details>
