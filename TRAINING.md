# Training and evaluation

Build the four targets in the [quick start](README.md). C++ handles the
corpus projection, fitting, scoring and inference. The shell scripts
orchestrate Git, downloads, checksum checks and the executables.

```sh
scripts/fetch.sh training
scripts/train.sh
scripts/fetch.sh models
scripts/parity.sh
scripts/fetch.sh folio
scripts/integration.sh
```

The integration script also uses jq. Successful CI runs retain the
development reports and a separate archive with the fitted layers, source
revision, checksums and credits. Corpus files, packs and weights stay
outside Git. See the [measured development results](validation/README.md).

## Inputs and split policy

The [CrispFolio register](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/SOURCES.md)
distinguishes labelled sources, inflection tables and plain texts. Use the
original labelled files for training. The [download script](scripts/fetch.sh)
pins revisions and digests. It never uses the test split for model selection.

| Language | Data | Use |
| --- | --- | --- |
| Hebrew | [IAHLT Knesset](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829) named-entity subset | CoNLL-U train and development files only. Modern parliamentary language. The entity recipe below uses the paired BIOSE files. |
| Ancient Greek | [MACULA Greek](https://github.com/Clear-Bible/macula-greek/tree/8423afe47b9e8f24b7772e808af45c7159a6fe7e/SBLGNT/tsv) | Koine. Hold out Luke, Ephesians and Philippians for development. Exclude John and James from both splits. Keep verses together and deduplicate XML IDs. |
| Latin, Arabic, Persian | [Original starter paradigms](data/paradigms.tsv) | Generate one example per stem and affix combination. These are small grammar examples with no independent accuracy estimate. |
| All except Hebrew | [CrispFolio inflection packs](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/b19dc9ccff504b28c79f89829f382187a2774fc9/packs) | Optional dictionary lookup at inference. Leave these share-alike tables out of training. |

The Greek converter selects the written word, lemma, word class and
morphology. It maps case, degree, gender, mood, number, person, tense and
voice when available. It maps aorist to past and infinitives and participles
to verb forms. These are lossy projections. Unsupported classes and words
with embedded spaces are excluded from scoring. The converter discards all
glosses and semantic domains. Development examples can share quotations
with training books. A book split alone cannot exclude parallels.

The [CrispFolio HF dataset](https://huggingface.co/datasets/cstr/crispfolio-sources)
has many unlabelled editions. Treat those as candidates for annotation.
Keep all editions of a passage together, record each source and licence,
screen for overlap and reserve independent authors for evaluation. The
[blind review panels](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/nlp-review-panels.md)
stay out of training. No changes to the hosted dataset are required.

## Fit another corpus

```sh
build/crispnlp-prepare exclude la conllu my-train.conllu my-dev.conllu > inputs/my-la-fit.conllu
build/crispnlp train la inputs/my-la-fit.conllu > out/my-la.morph
build/crispnlp evaluate la out/my-la.morph my-dev.conllu
```

The scripts exclude any training example whose full normalized token
sequence matches a development example. The comparison uses CoNLL-U
surface forms or JSON text alone. It leaves the original files unchanged.
Use distinct paths for the source and derived files. The bare training
commands do not perform this comparison.

Supply ten tab-separated CoNLL-U columns and blank lines between sentences.
The trainer uses ID, FORM, LEMMA, UPOS and FEATS. Keep features in canonical
order. It skips punctuation, symbols, empty nodes, words with missing lemma
or POS, and components of multiword ranges. The runtime has one reading per
surface. The [clitic trainer](#arabic-and-hebrew-clitics) keeps component
words in a separate analysis.

The model counts pairs of lemma edits and complete feature bundles. Each
edit retains a prefix of the normalized, case-folded form and rewrites the
remaining Unicode characters. Prefer a majority given the previous POS,
current POS and form with at least two votes. Fall back to the majority for
the current POS and form, then try the longest eligible suffix from six
characters down to two. Suffix edits require a shared prefix of at least two
characters in training, four votes and at least 75% agreement among eligible
observations. These thresholds are heuristics. The transparent model stores
one selected rule per key and a language/version header.

The scorer supplies gold boundaries and POS, including the preceding POS.
The identity baseline copies the input verbatim. The lemma column uses
identity on abstention. Feature and joint exact matches count only examples
with a supplied feature bundle and treat abstentions as misses. This measures
the morphology component alone. The raw CLI exposes abstentions directly.

`scripts/parity.sh` compares the raw native JSON byte for byte with
`crisp-ar` on two copies of each example. `scripts/integration.sh` reloads the
optional layers, checks that the original document survives and verifies
line batching. These comparisons do not measure linguistic quality.

## Credits and terms

- [IAHLT and the Hebrew IAHLT Knesset contributors](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/README.md),
  [CC BY 4.0](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/COPYING).
- [MACULA Greek Linguistic Datasets](https://github.com/Clear-Bible/macula-greek/),
  © 2022–2024 Biblica, Inc. [The Greek New Testament, SBL Edition](https://github.com/LogosBible/SBLGNT),
  edited by Michael W. Holmes, © 2010 Society of Biblical Literature and
  Logos Bible Software. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The projections and learned rules are modifications.
- [English Wiktionary](https://en.wiktionary.org/) contributors,
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  Extracted by Wiktextract (Tatu Ylonen, LREC 2022), [kaikki.org](https://kaikki.org/),
  packaged by [CrispFolio](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/packages/folio_import/lib/src/wiktionary.dart).
  The reader normalizes lookup keys and keeps the original headwords.
- [CrispNLP-GGUF](https://huggingface.co/cstr/CrispNLP-GGUF) credits
  apply to the [five downloads](data/models.tsv). See the
  [runtime evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/docs/multilingual-corpora.md)
  and [LatinCy notice](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/NOTICE.latincy).

## Pipeline scores

```sh
build/crispnlp evaluate-pipeline he inputs/he.gguf out/he.morph inputs/he-dev.conllu
```

The second evaluation reconstructs each sentence from surface forms and
`SpaceAfter=No`. It includes multiword surfaces as context but masks the
components from scoring. The Greek projection uses a space between words
and omits punctuation. The analyzer sees only the reconstructed text and
predicts boundaries and POS. Only an exact byte span and spelling align.
Unaligned targets count as misses, including for lemma and feature scores.
The last column requires POS, lemma and features together. No optional
dictionary contributes. This evaluates reconstructed sentences, so it
cannot establish paragraph segmentation quality or original typography.

## Contextual named entities

The optional C++ sequence model predicts people, locations and organizations.
Use the build in the README, including the `crispnlp-ner-data` target.
The model is separate from the POS and syntax GGUF. Training only needs
the tokenizer, supplied labels and a CPU. Evaluation also needs the
original model to score both systems on the same input.

```sh
scripts/fetch.sh models
scripts/fetch.sh training
scripts/fetch.sh ner
scripts/ner.sh
build/crispnlp analyze fa --model inputs/fa.gguf --entity-model out/fa.ner 'دانشگاه تهران در ایران است.'
```

All five language codes also accept your own UTF-8 JSON Lines. The following
row marks one location. Offsets count Unicode scalar values from zero with
an exclusive end. Preserve the exact characters when annotating. Analysis
output uses UTF-8 byte offsets.

```json
{"text":"תל אביב","label":[[0,7,"LOC"]]}
```

```sh
build/crispnlp-prepare exclude he jsonl inputs/he-train.jsonl inputs/he-dev.jsonl > inputs/he-fit.jsonl
build/crispnlp train-ner he inputs/he-fit.jsonl > out/he.ner
build/crispnlp evaluate-ner he inputs/he.gguf out/he.ner inputs/he-dev.jsonl
```

The trainer uses five passes of an averaged structured perceptron. It
scores normalized words, neighbors, sentence boundaries, prefixes and
suffixes up to four code points long, and transitions between BIO tags.
Viterbi decoding forbids an inside tag without a matching preceding
entity. Each sentence starts a fresh path. Training order is fixed.
Integer sums of the weights across training steps avoid rounding during
serialization. The common averaging denominator does not affect the best
path. No confidence probabilities are produced.

The supported labels are `PER`, `LOC` and `ORG`. `GPE` becomes `LOC`.
Other labels are ignored. Overlaps favor longer spans, breaking ties by
start then label. The trainer excludes a document if a selected span cuts
a token or crosses a sentence. Evaluation retains such targets as possible
misses. The report compares the original native spans with the sequence
model, with no phrase rules. Precision, recall and F1 use exact byte
boundaries and label, summed across documents. An adjacent pair of
single-word predictions is two mentions. Native predictions are never
joined using the reference. These are development metrics only.

### Entity data and attribution

The [download script](scripts/fetch.sh) verifies SHA-256 for IAHLT and
Git blob IDs for MultiCoNER. The [C++ adapters](tools/ner_data.cpp)
write derived examples and count excluded sentences. Keep the original
train and development partitions. Never mix the test files into training.

| Source | Projection |
| --- | --- |
| [Arabic IAHLT NER](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a), Israeli Association of Human Language Technologies, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Use original text and character spans from train and validation. Preserve combining marks. |
| [Hebrew IAHLT Knesset](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829), IAHLT and contributors, [CC BY 4.0](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/COPYING) | Pair the BIOSE and CoNLL-U files. Require component forms in the same order. Expand selected labels to entire printed multiword surfaces, including attached clitics. Exclude mismatched or unbalanced sentences. |
| [MultiCoNER v2 Farsi](https://huggingface.co/datasets/MultiCoNER/multiconer_v2/tree/4be2d62c912977ee26ed14d2553a4fe17ca3d980/FA-Farsi), Fetahu, Kar, Chen, Rokhlenko and Malmasi (SemEval 2023), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Read BIO tags from the Farsi train and dev files. Fold the Person, Location and Group subtypes into PER, LOC and ORG. Group includes sports and music groups. Exclude broken BIO sequences. |

Hebrew and Persian inputs reconstruct spaces between surfaces. This
changes the original typography. The three sources also differ in what
counts as a location or group. Compare models within each source.
No trained entity checkpoint is selected by default. Latin and Greek
still need independent, openly licensed span supervision.

## Split lemma and bundle training

After `scripts/fetch.sh models`, `scripts/fetch.sh training` and
`scripts/train.sh`, run `scripts/split.sh`. This fits Greek and Hebrew
from the same filtered files as the earlier models. To run one language
or a new corpus, use the same commands as below with its code and paths.

```sh
build/crispnlp train-split grc inputs/grc-fit.conllu > out/grc.split.morph
build/crispnlp audit grc inputs/grc.gguf out/grc.split.morph inputs/grc-dev.conllu
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.split.morph 'Ὁ παῖς γράφει.'
```

The `CrispNLP-split-1` file holds two predictors. The lemma predictor
requires a strict majority on the exact form and POS, normalized form
and POS, exact form alone or normalized form alone, in order. It falls
back to raw Unicode suffixes up to eight characters long. Generalized
edits must preserve at least two training characters, remove at most the
suffix length and win at least three votes and 75% of eligible observations.

A separate averaged perceptron predicts a complete feature string or
underscore using the two neighboring surfaces, previous and current POS,
word forms and character affixes. Training uses the supplied POS and
five passes in corpus order. Deployment uses predicted POS. Bundle
decisions can survive lemma abstention. Their consistency with the
lemma requires evaluation. The model uses integer sums and lexical tie
breaking. Original morphology files remain readable.

The [paired audit](validation/accuracy/README.md) explains how to
evaluate pretokenized CoNLL-U output from a separate system such as
Stanza. This step is optional. No reference model runs inside CrispNLP.

## Native lemma fallback

After the [quick start](README.md#get-started), run the following in
order. The downloads use the revisions and checksums in
[scripts/fetch.sh](scripts/fetch.sh). The `lemma` input adds two Knesset
and Wiki training sources plus the separate Wiki development file.

```sh
scripts/fetch.sh training
scripts/train.sh
scripts/split.sh
scripts/fetch.sh folio
scripts/fetch.sh lemma
scripts/lemma.sh
scripts/check-lemma.sh
scripts/lemma-panels.sh
```

The last two steps verify the measured artifacts, the CLI, the off switch
and per-document counts. Use the [development report](validation/lemma/README.md)
to interpret the numbers. To train on your own labelled corpus, use
`crispnlp-prepare exclude` with a separate development file first.
Train the fallback on a filtered CoNLL-U file as follows.

```sh
build/crispnlp train-lemma grc inputs/grc-fit.conllu > out/grc-fit.lemma
build/crispnlp audit-lemma grc inputs/grc.gguf out/grc.split.morph out/grc-fit.lemma inputs/grc-dev.conllu inputs/grc.folio
```

The TSV compares analysis with the fallback and optional dictionary to
analysis using the same GGUF and morphology file alone. It records
corrections and losses on matched targets. The `lemma_lexical` row
tracks protected whole-form predictions. The `lookup`, `inflection`,
`edit` and `copy` rows describe the actual fallback decisions.

### Training inputs and attribution

- Greek and the Hebrew base fit use the previously credited MACULA and
  Knesset named-entity subset. The additional parliamentary data comes
  from the [full Knesset training file](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/blob/604cb05eacc95e2fc83a5b7b888815f22953b829/he_iahltknesset-ud-train.conllu)
  by IAHLT and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  We exclude 16 passages matching the original development set and 993
  matching the original training file, adding 966. The retained Knesset
  training protocols share no protocol identifier with the eight in development.
- [Hebrew IAHLTwiki](https://github.com/IAHLT/UD_Hebrew-IAHLTwiki/tree/57af434f22bf88f4e75ccaa43bc1426952ac2fa0)
  contributes 4,298 training passages. None matched the original Knesset
  training or development files. The 348 Wiki development passages have
  zero normalized whole-passage matches in the combined training data.
  No test file is used. Keep the [Wiki model terms](data/HEBREW-WIKI.md)
  with the separate `hebrew-wiki-cc-by-sa` archive. The Wiki-derived
  models are optional and distributed under CC BY-SA 4.0.
- The Greek CrispFolio pack is used only during analysis. Its Wiktionary
  credits above apply. Stanza supplied no training examples.

### Learning to predict unknown forms

The trainer deduplicates (form, POS, lemma) triples. It assigns normalized
spellings to five deterministic groups. For each group it builds affix rules
and a lexicon from the other four. Each rule keeps a common contiguous
stem of at least two characters and changes a prefix, a suffix or both.
Candidate generation also allows copying and restoring previously seen
citation spellings. An averaged perceptron learns to rank the candidates
using the held-out forms whose reference lemma is among the choices.
Features include POS, affixes, learned edit support and the frequency
of the proposed headword among distinct training types.

A `CrispNLP-lemma-1` file contains the distinct annotated types and
the learned weights. Treat it as derived data when sharing. At inference
the loader rebuilds the lexicon from all training types. An unambiguous
normalized lookup wins, then a single inflection candidate, then the
highest-scoring edit or copy. Greek lookup can ignore diacritics in the
training lexicon and try acute for grave accents in the inflection pack.
POS, native readings, existing whole-form predictions and grammatical
features are preserved. Tokens longer than 48 Unicode code points,
punctuation, symbols and tokens without POS bypass the ranker.

## Corpus-specific models

Run after building the CLI and preparation tool and fetching the GGUFs.
The starter paradigms are the comparison point. Read the
[separate source terms](data/CORPORA.md) before distributing outputs.

```sh
scripts/fetch.sh training
scripts/train.sh
scripts/fetch.sh corpora
scripts/corpora.sh
scripts/check-corpora.sh
```

[Input hashes](data/corpora.tsv) cover only the selected source files.
The scripts reserve all development inputs before training. The overlap
filter compares normalized, length-delimited token sequences without
reading gold labels. The filter ignores whitespace between CoNLL-U
surfaces. It is an exact sequence check and cannot exclude paraphrases.
Both Persian training sets are checked against **both** Persian development
splits. Each corpus gets its own fitted layers.

| Source | Unit | Kept for training | Removed for development overlap |
| --- | --- | ---: | ---: |
| LLCT | sentence | 6,835 | 454 |
| Seraji | sentence | 4,791 | 7 |
| PerDT | sentence | 26,194 | 2 |
| UniMorph | isolated form | 124,711 | 749 |
| QuranMorph, local only | verse | 5,643 | 26 |

To reproduce the last stage on one corpus, use the generated fit split.

```sh
stem=out/extra/fa_perdt
build/crispnlp train-pos fa inputs/ud/fa_perdt-fit.conllu > "$stem.pos"
build/crispnlp audit-pos fa inputs/fa.gguf "$stem.morph" "$stem.lemma" "$stem.pos" inputs/ud/fa_perdt-ud-dev.conllu
```

`train-pos` fits an averaged multiclass perceptron in five passes.
Inputs include raw and normalized surface spellings, affixes and immediate
neighbors. Gold lemmas, morphology and adjacent gold tags are absent from
the classifier inputs. The learner uses the same eligibility filter as
the split trainer. Ignore punctuation, symbols, empty nodes, rows without
POS or lemma and component words under multiword surfaces. Tokens remain
in the input context where they have a surface. The predictions can
differ from the GGUF. The analyzer retains native punctuation and symbol
tags. [Paired counts](validation/corpora/README.md) include all regressions.

### Arabic sources

`crispnlp-prepare unimorph` reads only the original UniMorph `ara` file.
It skips 1,708 rows with spaces, keeping 138,295 single-word pairs.
Hold out all paradigms whose normalized headword hashes to zero modulo
ten with 32-bit FNV-1a. Then exclude normalized training forms that appear
in development. Labels preserve noun, verb or adjective and selected
case, definiteness, number, gender and verb features. The adapter omits
INFM and LGSPEC1. This is a projection for paradigm analysis.

`train-lemma ar FIT.conllu --unpointed` requires unpointed headwords.
The C++ model aligns unpointed forms and headwords by longest common
subsequence, recording which letters to copy and insert. It votes over
scripts shared by forms of the same length and vowel or affix pattern.
The format has its own header. Standard rankers retain their original
behavior. POS and feature prediction also use patterns from the original
vocalized spelling. Unknown patterns can still fall back to the unpointed
word. No dictionary of development headwords is consulted.

After reviewing the [QuranMorph terms](data/CORPORA.md), the optional
local research commands are

```sh
scripts/fetch.sh quranmorph
scripts/corpora.sh quranmorph
cmp out/local/ar_qm.pos.tsv validation/corpora/ar_qm.pos.tsv
```

The adapter restores position order within verses and reserves chapters
divisible by ten. It removes combining marks and tatweel and maps alif
wasla to plain alif. Qabas alternatives must agree on the first word of
the citation after removing terminal sense digits. Unsupported tags,
compound or ambiguous labels, conflicting citations and spaced forms
remain in context with their targets masked. This leaves 74,806 of
77,429 words across 6,236 verses before training exclusion. Of 6,416
development words, 6,194 are scored. Only perfective, imperfective
or imperative verbs have projected feature targets. The score therefore
measures agreement with a simplified mapping of the source labels.
All derived files stay under ignored input or local output paths.

### POS ablations on Greek and Hebrew

After the [native lemma fallback](#native-lemma-fallback) recipe, run
`scripts/pos.sh` to fit the same tagger on the filtered Greek and Hebrew
sources and reproduce [all paired runs](validation/corpora/README.md#does-replacing-pos-help-greek-and-hebrew).
Pass `--pos-model out/grc-fit.pos` with the Greek split morphology and
lemma files to try the Greek fit. The expanded Hebrew fit uses
`--pos-model out/he-all.pos` together with `he.extended.morph` and
`he-all.lemma`. The expanded Hebrew weights share the
[Wiki derivative terms](data/HEBREW-WIKI.md).

## Contextual morphology

Use the [corpus fits](#corpus-specific-models) for Latin or Persian.
For Greek and Hebrew, prepare the [POS comparisons](#pos-ablations-on-greek-and-hebrew)
first. All training and prediction run in C++17. The optional context
model replaces the feature string on supported tags. It preserves native
lexical overrides, punctuation, symbols, unsupported tags, POS, lemmas,
spans, heads and entity analysis. Load a matching tagger and annotation
scheme. The loader checks the language, not the treebank.

```sh
scripts/context.sh latin-persian
scripts/context.sh greek-hebrew
```

Each script repeats the fits, verifies SHA-256 digests and compares paired
development reports byte for byte. It checks JSON with the new model
enabled and disabled. To train one model from an already screened fit
and compare it with exactly the same pipeline without that layer, run

```sh
mkdir -p out/context
stem=out/extra/la_llct
build/crispnlp train-context la inputs/ud/la_llct-fit.conllu --wide > out/context/la_llct.wide.ctx
build/crispnlp audit-context la inputs/la.gguf "$stem.morph" "$stem.lemma" "$stem.pos" \
  out/context/la_llct.wide.ctx inputs/ud/la_llct-ud-dev.conllu
```

The optional last argument of `audit-context` is a CrispFolio pack,
used on both sides of the comparison. The Greek runs use the same
`inputs/grc.folio` as the earlier Greek pipeline. After the optional
[QuranMorph preparation and fit](#arabic-sources), run
`scripts/context.sh quranmorph` for local evaluation. It keeps all models
under `out/local`. Isolated Arabic UniMorph forms lack context and are
outside this experiment.

### How it works

The averaged perceptron runs six passes in corpus order. Each candidate
receives a score for its exact feature string plus scores shared by
bundles containing the same individual attributes. Decoding chooses a
complete bundle observed with the current POS. For a raw spelling and POS
observed at least three times, the final pass restricts the choice to the
bundles observed for that pair. The training search and preliminary
agreement predictions use the entire POS inventory.

- The default trainer uses spelling, Unicode affixes, neighboring words
  and tags, including two positions to either side. Training uses the
  corpus POS labels. Analysis uses the pipeline's predicted POS.
- `--agreement` first predicts feature bundles for the entire sentence,
  then uses those predictions up to two positions to either side. The
  first guesses are frozen before making updates on that sentence or
  refining any token. This avoids feeding a gold neighbor bundle into
  prediction. It does not impose mandatory grammatical agreement.
- `--wide` adds word combinations, context up to four positions away
  and the nearest adposition and verb or auxiliary within six positions
  in each direction, stopping that search at punctuation.
- `--compact` fits the wide model after removing static features seen
  only once among examples with competing labels. Agreement features
  are generated during training and remain eligible.

Development examples use the same alignment and eligibility rules as
the [earlier paired comparisons](validation/corpora/README.md).
The underscore is a possible training output, distinct from a masked
target. Reference morphology, lemma and dependency labels never serve
as input features. A row requires an annotated POS and lemma to supply
a target. [Results and diagnostics](validation/context/README.md)
separate the ceiling imposed by the existing POS and lemma decisions
from the remaining feature errors.

## Joint readings

Run the [context recipe](#contextual-morphology) first, including its
upstream fits. The following checks retrain from the same screened files,
verify [model hashes](validation/joint/SHA256SUMS), compare the earlier
scores and check that disabling the layer restores the earlier output.

```sh
scripts/joint.sh greek-hebrew
scripts/joint.sh latin-persian
```

For a single example, use the screened PerDT training file and the matching
split morphology, lemma and POS files.

```sh
mkdir -p out/joint
stem=out/extra/fa_perdt
build/crispnlp train-joint fa inputs/ud/fa_perdt-fit.conllu > out/joint/fa_perdt.joint
build/crispnlp audit-joint fa inputs/fa.gguf "$stem.morph" "$stem.lemma" "$stem.pos" \
  out/joint/fa_perdt.joint inputs/ud/fa_perdt-ud-dev.conllu --joint-retag
```

For custom training pass ten-column CoNLL-U with the intended surface
spellings and consistent feature order. Reserve evaluation works before
fitting. The C++ trainer uses complete triples of UPOS, lemma and FEATS
(including `_` for empty FEATS). It skips punctuation, symbols, empty
nodes, multiword components and rows without an explicit lemma or POS.
Multiword surfaces supply context. It ignores dependency annotations.
Forms with more than 48 readings are omitted from the lexicon.

A structured averaged perceptron makes six passes over sentences with
ambiguous readings. It scores neighboring spellings, affixes, frequent
tags from the training lexicon, reading counts, tag and feature transitions
and pairs of lemmas. Viterbi decoding finds the highest scoring path in
each sentence. Unknown or protected words break the transitions. The
decoder leaves native lexical readings, punctuation and symbols alone.
`--joint-retag` applies a selected triple only if POS or lemma changes.
This keeps earlier feature predictions for agreeing analyses. The decoder
runs after optional context refinement and before noun chunk extraction.

The separate `train-joint --suffixes` experiment learns replacements of
up to five Unicode characters, preserving at least one stem character.
The longest supported ending supplies up to six alternatives for unseen
words. Each rule needs two distinct forms, with at least six supporting
votes across retained rule types before truncation. Training simulates
unknowns on singletons and masks the target if no proposed reading
matches. The [comparisons](validation/joint/README.md) show regressions.
These models stay out of the archives.

`audit-joint` accepts `--context-model FILE` and `--inflections FILE` for
both sides of a comparison. The [script](scripts/joint.sh) lists each
configuration. Greek uses the CrispFolio pack at inference. Keep its
[credits](#credits-and-terms) separate. For the optional local Arabic projection
run `scripts/joint.sh quranmorph` after the QuranMorph corpus recipe.
That fit stays under `out/local`. Never bundle it with the isolated
Arabic inflections.

## Choosing among readings

Use the [joint recipe](#joint-readings) first. These commands start from
screened training files and train C++ selectors without modifying the
existing POS, lemma, feature or joint models.

```sh
scripts/selector.sh la_llct
scripts/selector.sh fa_seraji
scripts/selector.sh fa_perdt
```

Append `fit` to skip development scoring or `audit` to reuse fitted
selectors. Both Persian runs also evaluate on the opposite development
panel. The [paired reports](validation/selector/README.md) include all
experiments. Fitted selectors use the same source terms as the
[corresponding UD layers](data/CORPORA.md).

### Training data

The C++ command `crispnlp-prepare folds LANG FIT.conllu PREFIX` writes
`PREFIX.0.conllu` and `PREFIX.1.conllu`. It keeps normalized duplicate
sentences, explicit CoNLL-U documents and Latin LLCT charter IDs together,
including transitive matches. It assigns larger groups first to the half
with fewer sentences. Within each half the source order is preserved.

For each half, the script fits fresh morphology, POS, lemma and joint
models, adding wide context for Latin. It reconstructs text from the
opposite half and obtains predictions before consulting the reference
labels. Both halves use the same pretrained GGUF. The split controls
exposure in the refitted models. The GGUF's original training exposure
is outside this control. Development answers never supply examples.

To collect examples using custom fits and train the two variants, use
the following pattern with the corresponding layer paths for each half.
Supply `--context-model FILE` and `--inflections FILE` when needed.

```sh
for i in 0 1; do
    stem=fold.$i
    build/crispnlp select-examples fa inputs/fa.gguf "$stem.morph" "$stem.lemma" \
      "$stem.pos" "$stem.joint" "fold.$((1-i)).conllu" > "choices.$i"
done
build/crispnlp train-selector fa choices.0 choices.1 > pair.sel
build/crispnlp train-selector fa choices.0 choices.1 --rank > ranked.sel
```

The pairwise model learns on disagreements where exactly one answer is
correct. The ranker considers each distinct available reading and keeps
a zero score for retaining the earlier prediction. A training example
requires a correct choice among these options. Neither method inserts
missing answers. Both train on aligned words, including those with an
empty feature bundle. The intermediate files contain derived training
data. Keep them with the source corpus.

Both variants use an averaged perceptron with eight passes. Evidence
includes the predicted readings, their differences, form, neighbors,
suffixes and training counts. The pairwise selector uses the original
GGUF tag as another vote. The ranker uses the joint decoder's preferred
reading, contextual words paired with the feature bundle and neighboring
corpus POS tags. It scores every alternative before changing any tags,
then applies the decisions in a second pass. It does not rerun Viterbi
after a change. Recreate both fold files with this version before fitting.
The reader rejects earlier rank files with different feature definitions.

### Paired scoring

`audit-joint` with `--selector-model FILE` compares with full joint
replacement. Use `--prior-retag` to compare with the earlier retag mode
instead. The flag affects only the comparison pipeline. Use the same
base layers for [inventory diagnostics](validation/selector/README.md).

```sh
stem=out/extra/fa_seraji
build/crispnlp audit-inventory fa inputs/fa.gguf "$stem.morph" "$stem.lemma" \
  "$stem.pos" out/joint/fa_seraji.joint inputs/ud/fa_seraji-ud-dev.conllu
```

## Morphology from the predicted lemma

Run the [joint recipe](#joint-readings) for Greek and Hebrew first.
The two commands below train one C++ model per language. They score
unseen spellings and full application separately, verify the prior
counts and exercise the disable switch.

```sh
scripts/paradigm.sh grc
scripts/paradigm.sh he
```

For custom training, pass a screened ten-column CoNLL-U file with
consistent surface forms, lemmas, POS tags and feature bundles.

```sh
mkdir -p out/paradigm
build/crispnlp train-paradigm grc inputs/grc-fit.conllu > out/paradigm/grc.paradigm
build/crispnlp audit-joint grc inputs/grc.gguf out/grc.split.morph \
  out/grc-fit.lemma out/grc-fit.pos out/joint/grc.joint inputs/grc-dev.conllu \
  --context-model out/context/grc.agree.ctx --inflections inputs/grc.folio \
  --joint-retag --paradigm-model out/paradigm/grc.paradigm
```

The trainer uses the [context model](#contextual-morphology) with a
second pass for agreement. For each supervised word, it learns from
the annotated lemma during training. During analysis and evaluation
it receives the pipeline's predicted POS and explicit lemma. An
incorrect lemma can therefore cause a feature error. No reference
head, relation or neighboring reference bundle enters a predictor.
The Greek CrispFolio pack supplies candidates at inference only.

The model compares lemma and surface endings, tests identity, and
records the prefix and suffix edits around the longest shared substring.
It limits the substring search to inputs with at most 48 Unicode
characters on each side. Greek stem comparisons ignore combining
marks. The original spelling is still available for accent-sensitive
predictions. Multiword components and rows missing a POS or lemma
supply no supervised reading. An underscore in FEATS is a valid
outcome.

The model records every exact spelling that supplied a training
target. By default it can change features only on other spellings.
`--paradigm-all` also permits changes on seen spellings. Both modes
protect native lexical readings, punctuation, symbols and words with
no predicted lemma. The [paired audits](validation/paradigm/README.md)
keep earlier models, token boundaries, POS and lemmas fixed.

## Latin, Persian and Arabic inflections

Start from the [corpus fits](#corpus-specific-models). For Latin and
Persian, also run the [joint models](#joint-readings) and train the
[Seraji selector](#choosing-among-readings). The comparison checks the
prior correct counts and unchanged alignment, POS and lemmas. It tests
both scopes on the same passages and verifies the disable switch.

```sh
for id in ar_ara la_llct fa_seraji fa_perdt; do scripts/paradigm.sh "$id"; done
shasum -a 256 -c validation/inflections/SHA256SUMS
for report in validation/inflections/*.tsv; do cmp "$report" "out/paradigm/${report##*/}"; done
```

For a standalone comparison without a joint model, pass the predicted
POS, lemma and morphology models to `audit-paradigm`. This example uses
the [UniMorph fit](validation/corpora/README.md#arabic-error-analysis)
with unpointed headwords. Add `--paradigm-all` to include seen spellings.

```sh
stem=out/extra/ar_ara
build/crispnlp audit-paradigm ar inputs/ar.gguf "$stem.morph" "$stem.lemma" \
  "$stem.pos" out/paradigm/ar_ara.paradigm inputs/ud/ar_ara-ud-dev.conllu
```

The feature model uses separate vowel patterns for the observed Arabic
word and predicted headword. It encodes the positions of vowel marks,
affix letters and endings alongside the existing edit and context features.
The [full results](validation/inflections/README.md) include a feature
regression on isolated Arabic words and a comparison with Latin and
Persian. The Latin fit is available through the recipe only.

## Arabic news

This separate research experiment uses [UD Arabic PADT](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/e9744f8efb593ce746c46df3edfbfb102957b38a).
Review the [source credits and noncommercial terms](data/CORPORA.md#arabic-news-research)
before opting in. The regular workflow never fetches this corpus or
uploads the learned layers. The [manifest](data/padt.tsv) lists only
training and development files. The [aggregate reports](validation/padt/README.md)
and digests are sufficient to check a fresh run.

```sh
scripts/fetch.sh models
scripts/fetch.sh padt
scripts/padt.sh
```

The recipe screens training passages against development text and
compares the fitted POS layer with the original GGUF tags. It also
tests replacing entire readings, retagging and predicting feature
bundles from the predicted lemma. All PADT models stay in `out/local`.

For Arabic sources with vocalized **headwords**, fit a separate lemma
ranker. In C++ pass `LemmaMode::Vocalized` to `train_lemma`.

```sh
build/crispnlp train-lemma ar inputs/ud/ar_padt-fit.conllu --vocalized > out/local/ar_padt.vocalized.lemma
```

Within each training fold the model aligns form and lemma consonants,
learns which letters to copy and where to insert vowels, and proposes
a candidate without an initial definite article when present. The
ranker compares these proposals with the usual spelling edits, attested
headwords and the original form. The held-out spelling and all its
POS alternatives remain outside that fold's candidate tables.
A distinct header selects this behavior at load time. Use
`--unpointed` for the separate UniMorph recipe with unpointed lemmas.

## Arabic and Hebrew clitics

This layer learns from the printed CoNLL-U range and its component
rows. Use the same pinned runtime and model inputs as the surface
experiments. Screen the complete passages **before** expanding them.
The trainer ignores empty nodes and dependency labels. It learns the
expansion of each printed token and fits the [joint decoder](#joint-readings)
with suffix backoff on the resulting word sequences. Both sets of
parameters are saved together.

For Hebrew, start with the screened `inputs/he-all.conllu` from
`scripts/lemma.sh` and the Knesset and Wiki development inputs.

```sh
scripts/clitics.sh he
shasum -a 256 -c validation/clitics/he.clitics.sha256
for panel in he wiki; do
  cmp "validation/clitics/$panel.clitics.tsv" "out/clitics/$panel.clitics.tsv"
done
```

Arabic uses the optional [news research inputs](#arabic-news). Review
the [noncommercial terms](data/CORPORA.md#arabic-news-research) first.
The workflow does not download the data or distribute the trained file.

```sh
scripts/fetch.sh models
scripts/fetch.sh padt
scripts/clitics.sh ar
shasum -a 256 -c validation/clitics/ar.clitics.sha256
cmp validation/clitics/ar_padt.clitics.tsv out/local/ar_padt.clitics.tsv
```

To use your own screened Arabic training and evaluation inputs, run

```sh
mkdir -p out/local
build/crispnlp train-clitics ar fit.conllu > out/local/custom.clitics
build/crispnlp audit-clitics ar inputs/ar.gguf out/local/custom.clitics dev.conllu
```

Use `he` and the Hebrew GGUF for Hebrew data. A range must be followed
by all its numbered components. Supply at least one multiword example
and at least one word with a usable POS and lemma. Training learns
the most frequent expansions and reuses templates by copying a
contiguous stem of at least two Unicode scalars. A productive template
can trim at most four characters at each end, restore letters and add
neighboring words. Templates need two training occurrences to apply
to new spellings. Longer inputs beyond 48 scalars and irregular edits
use exact lookup only.

At inference, the candidate set for a known spelling contains its
attested expansions. An unknown spelling can be retained or expanded
by matching templates. An averaged perceptron chooses among candidates
using the spelling, affixes, stem frequency and neighboring printed
words. During fitting it hides unambiguous printed spellings seen
at most three times and subtracts their contribution to stem counts.
It also checks support for the stem with or without the definite article.
The word decoder sees the predicted sequence and whether each word
is the first, middle or last part of a group or stands alone. The
[paired reports](validation/clitics/README.md) compare keeping tokens
intact, exact spelling lookup and learned decisions on identical text.

## Arabic neural name model

The [reproduction recipe](validation/name-net/README.md#reproduce)
prepares screened training and validation TSV files and runs the
C++ trainer. For your own annotated data, use separate documents
for each split and keep evaluation passages out of both.

```sh
build/crispnlp train-name-net ar inputs/ar.gguf train.tsv val.tsv > custom.names
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model custom.names --format components 'كتبت ليلى عن تونس.'
```

Each UTF-8 input line contains four tab-separated fields without a header.

| Field | Values |
| --- | --- |
| Document ID | Nonempty identifier shared by all sentences of one document |
| Sample flag | 1 includes the sentence in the neural fit or validation. A training row with 0 contributes only to the spelling index. |
| Labels | One character per word. Use 1 for a positive, 0 for a negative and ? to skip the word. |
| Text | Original word spellings separated by one ASCII space |

For example, this row labels the first and third words as names.

```text
article-1	1	101	ليلى زارت تونس
```

The trainer uses labels only at exact written word intervals. The
validation file sets separate thresholds for unknown tags and for
common nouns or adjectives. The decoder preserves adjectives even if
the shared cutoff is met. Use the same GGUF at training and inference.
A model can contain source spellings and counts. Keep attribution and
the applicable source terms with any shared model.

### Separate supervision for unknown words

The [paired model recipe](validation/name-pair/README.md#reproduce)
trains the same C++ architecture twice on identical sentences. The
original classifier supplies the noun decision. The second classifier
also counts organization and facility mentions as positives. Its X
threshold applies only to additional decisions beyond exact native
person or location matches.

For your own data prepare both versions of the four-column TSV files
above with the same document, sample and text columns. Use the same
GGUF for both. Check the trainer's validation counts for each intended
group. A threshold of 2 disables that group. The public file format is
a header line followed by the two complete trainer outputs in order.

```sh
build/crispnlp train-name-net ar inputs/ar.gguf train.tsv val.tsv > nominal.names
build/crispnlp train-name-net ar inputs/ar.gguf broad-train.tsv broad-val.tsv > unknown.names
{
  printf '%s\n' 'CrispNLP-name-pair-1 ar'
  cat nominal.names unknown.names
} > custom.pair.names
```

Use `--resolve-names --name-model custom.pair.names` to analyze text.
The broader model replaces the original X decision even if the new
threshold disables it. Verify the effect on reviewed POS before use.

## Arabic news component POS

Use the [IAHLT training and evaluation recipe](validation/news-pos/README.md#reproduce)
for direct component supervision. Its [source terms](data/CORPORA.md#reviewed-arabic-news-pos)
differ from those of the IAHLT entity corpus. Keep derived models separate.

`train-news-pos ar GGUF TRAIN.tsv DEV.tsv` fits the classifier in C++ on
the actual GGUF predictions. Pass disjoint document IDs. The trainer
checks byte intervals and calibrates the integer scores on development
data. It writes the model to standard output. The [single-file recipe](validation/news-pos/README.md#single-file)
adds that model to a fresh GGUF and compares the embedded and separate
classifiers. Neither form requires Python at inference time.

Append `--boundaries` to the training command to learn internal word boundaries
and tags for new spans. The [boundary recipe](validation/news-splits/README.md)
checks that the POS weights are unchanged and scores both modes on raw text.
Only words fully covered by training labels teach the splitter. The
`--news-splits` inference option uses this second model version.

Use `--crossfit` on `train-news-pos` to gather additional threshold evidence
from four groups of held-out training articles. Each group needs usable
POS examples. Assign a consistent ID to all rows of an article and keep
development articles separate. The [tested recipe](validation/news-crossfit/README.md)
combines this option with `--boundaries`. Cross-fitting changes training
time and the exported cutoffs. The inference command stays the same.

## Component POS calibration

Use a separate labelled CoNLL-U sample for calibration. Exclude test
sentences and near-duplicates before fitting either the clitic model or
the selector. Keep the same language, GGUF, clitic model and annotation
convention at inference. The C++ command expects `ar` or `he`. For
example, after training a custom Arabic clitic model and preparing
a separate `calibration.conllu`, run the following.

```sh
build/crispnlp train-component-pos ar inputs/ar.gguf out/local/custom.clitics \
  calibration.conllu > out/local/custom.component-pos
build/crispnlp analyze ar --model inputs/ar.gguf --format components --learned-splits \
  --clitic-model out/local/custom.clitics --component-pos out/local/custom.component-pos \
  'كتب الطالب رسالة.'
```

Training reports sentence and disagreement counts and the net fixes
on each calibration half to standard error. The output file can contain
no accepted rules when no setting passes both calibration checks. Its
header checks the language. Keep source and model digests with the
file to identify the matching inputs. See the [paired comparison](validation/component-pos/README.md)
for the screened Arabic and Hebrew recipes. Calibration can store
source spellings. Apply the source terms to the fitted artifact.

## Word readings

Run the [clitic recipe](#arabic-and-hebrew-clitics) for the same
language first. Both stages use the same screened passages. The
second stage checks the training input and frozen decoder hashes.

For Hebrew, run

```sh
scripts/words.sh he
shasum -a 256 -c validation/words/he.words.sha256
for report in validation/words/{he,wiki}.*.tsv; do
  cmp "$report" "out/clitics/${report##*/}"
done
```

For Arabic PADT, the same [research restrictions](data/CORPORA.md#arabic-news-research)
apply to both models. Only aggregate results and checksums are public.

```sh
scripts/words.sh ar
shasum -a 256 -c validation/words/ar.words.sha256
for report in validation/words/ar_padt.*.tsv; do
  cmp "$report" "out/local/${report##*/}"
done
```

For a custom fit, use the same CoNLL-U as for `train-clitics`.

```sh
build/crispnlp train-words ar fit.conllu > out/local/custom.words
build/crispnlp audit-words ar inputs/ar.gguf out/local/custom.clitics out/local/custom.words dev.conllu
```

The trainer flattens annotated component sequences, retaining each
word's position within its printed token. It fits a POS classifier,
a lemma ranker with held-out spelling folds and a two-pass model
of whole feature bundles. Arabic uses vocalized lemma edits. The
feature model sees predicted agreement cues in the second pass,
including evidence from neighboring words. It uses the role within
the printed token and the nearest preceding verb, adposition or
auxiliary up to four positions away, stopping at punctuation.

At inference, the clitic decoder first chooses word forms from text.
The second stage keeps dictionary POS and lemmas. It applies the
following rules to other words before predicting bundles.

- In Arabic, keep a suffix analysis tagged X if the word tagger
  or native tag agrees. Otherwise use the native tag on intact
  tokens when available and the word tagger elsewhere.
- In Hebrew, retain suffix analyses unless the tagger predicts a
  verb or newly identifies a proper name. Use the word tagger where
  the decoder lacks a reading.

The lemma ranker supplies lemmas on replacements. Contextual
morphology updates bundles except on preserved suffix readings and
known Hebrew proper names. Append `--word-backoff` to `audit-words`
or `analyze` to preserve all dictionary bundles.

The [paired audit](validation/words/README.md) checks that the two
analyzers produced identical printed spans and ordered word forms
before scoring. Each run compares with the original clitic decoder.

## Arabic case correction

This optional C++ model refines expanded Arabic word readings. Follow
the [word training steps](#word-readings) for Arabic first. The same
[PADT research terms](data/CORPORA.md#arabic-news-research) apply.
The following script verifies the input and model hashes, trains the
case model and compares the two [paired reports](validation/peer/README.md#arabic-case-correction).

```sh
scripts/case.sh
build/crispnlp analyze ar --model inputs/ar.gguf --clitic-model out/local/ar.clitics \
  --word-model out/local/ar.words --case-model out/local/ar.case \
  --format expanded 'وكتب رسالة للبيت.'
```

For custom Arabic data, fit the clitic, word and case models on the
same screened training passages. In this audit the prior is the full
word model without case correction. Omitting `--case-model` restores
the original audit against the clitic decoder.

```sh
build/crispnlp train-case ar fit.conllu > out/local/custom.case
build/crispnlp audit-words ar inputs/ar.gguf out/local/custom.clitics \
  out/local/custom.words dev.conllu --case-model out/local/custom.case
```

The two-pass classifier learns case from the component annotations.
It uses POS, lemma, group position, definiteness, gender and number,
and looks up to seven words away for nominal heads, verbs and
adpositions. It removes one-off input features before fitting.
During training the first pass supplies predicted cases to the
second pass. Neighboring reference cases and dependency labels are
never used as predictors. At inference all cues come from the predicted
word sequence. The pass replaces only an existing Case value and
leaves predicted numerals unchanged. Use the full word model with
this option. Backoff mode protects dictionary readings and cannot
be combined with case correction.

## Comparing word readings

The optional [offline comparison](validation/peer/README.md) runs
without requiring a peer at inference.
The input for export and review may have unannotated CoNLL-U rows
using `_` placeholders. Preserve printed ranges and `SpaceAfter=No`.
For scoring, supply the annotated version of the same input.

```sh
build/crispnlp export-words he inputs/he.gguf out/clitics/he.clitics \
  inputs/he-dev.conllu > out/he.forms.jsonl
```

Run the external analyzer separately on the predicted form arrays.
Write one flat CoNLL-U sentence per JSON line, preserving each form
and its one-based ID. Use columns 2, 3, 4 and 6 for form, lemma, UPOS
and FEATS. Represent missing values by `_`. Keep all punctuation and
use no ranges or empty nodes. The scorer compares exact strings.
An unmarked bundle (`_`) is a valid outcome. Missing POS or lemma
values count as misses.

```sh
build/crispnlp compare-words he inputs/he.gguf out/clitics/he.clitics \
  out/clitics/he.words inputs/he-dev.conllu out/he.iahltwiki_nocharlm.conllu
build/crispnlp compare-words he inputs/he.gguf out/clitics/he.clitics \
  out/clitics/he.words inputs/he-dev.conllu out/he.iahltwiki_nocharlm.conllu \
  --review > out/he.iahltwiki_nocharlm.review
```

The tab-separated review file lists disagreements and incomplete
readings. It skips pairs where both predict punctuation or both
predict symbols. Passage and component indices start at one.
Parent offsets are zero-based, half-open UTF-8 bytes within the
reconstructed passage. For Arabic add `--case-model out/local/ar.case`
to compare or review the corrected predictions. Only use output after
a successful exit. Review files can contain source text and model
predictions. Keep them outside version control.

### Reproduce the screened comparison

Start with the model files and inputs in [Word readings](#word-readings)
and [Arabic case correction](#arabic-case-correction). Use the pinned
Arabic training split and the public UD 2.17 Hebrew training splits as
proxies for potential peer exposure. The Hebrew checks use the
[Wiki](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTwiki/tree/r2.17)
and [Knesset](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTKnesset/tree/r2.17)
repositories. Preserve their source terms. The [screening results](validation/peer/README.md#exposure-checks)
explain why the Wiki peer is used on both Hebrew panels.

```bash
set -euo pipefail
mkdir -p inputs/peer
for name in he_iahltwiki he_iahltknesset;do
 if [[ $name == he_iahltwiki ]];then src=Hebrew-IAHLTwiki;else src=Hebrew-IAHLTKnesset;fi
 curl -fsSL --retry 4 "https://raw.githubusercontent.com/UniversalDependencies/UD_$src/r2.17/$name-ud-train.conllu" -o "inputs/peer/$name.conllu"
done
cp inputs/ud/ar_padt-ud-train.conllu inputs/peer/ar_padt.conllu
for spec in 'ar_padt ar_padt' 'he he_iahltwiki' 'he he_iahltknesset' 'wiki he_iahltwiki' 'wiki he_iahltknesset';do
 read -r panel source <<< "$spec"
 lang=he; dev=inputs/$panel-dev.conllu
 if [[ $panel == ar_padt ]];then lang=ar;dev=inputs/ud/ar_padt-ud-dev.conllu;fi
 echo "screen $panel $source"
 build/crispnlp-prepare exclude "$lang" conllu "$dev" "inputs/peer/$source.conllu" > "inputs/peer/$panel.$source.screened.conllu"
done
shasum -a 256 -c validation/peer/screen.sha256
build/crispnlp export-words ar inputs/ar.gguf out/local/ar.clitics \
  inputs/peer/ar_padt.ar_padt.screened.conllu > out/ar_padt.forms.jsonl
for panel in he wiki; do
  build/crispnlp export-words he inputs/he.gguf out/clitics/he.clitics \
    "inputs/peer/$panel.he_iahltwiki.screened.conllu" > "out/$panel.forms.jsonl"
done
```

The offline run used Stanza 1.15.1, PyTorch 2.11.0 CPU and
[resources 1.15.0](https://github.com/stanfordnlp/stanza-resources/blob/main/resources_1.15.0.json).
Place the manifest at `refs/resources.json` and the model files under
`refs/ar` and `refs/he` as listed in [peer.sha256](validation/peer/peer.sha256).
The public model paths are relative to the models folders for
[Arabic](https://huggingface.co/stanfordnlp/stanza-ar/tree/v1.15.0/models)
and [Hebrew](https://huggingface.co/stanfordnlp/stanza-he/tree/v1.15.0/models).
The Knesset package is needed only for the unscreened diagnostic.

The following adapter belongs to the external Stanza environment.
CrispNLP builds, trains and runs in C++ without it. Save the adapter
as `out/peer.py` and run it from the repository root.

```python
import json
import sys
import stanza
import torch

torch.set_num_threads(2)
lang, package, panel = sys.argv[1:]
processors = {k: package for k in ("tokenize", "pos", "lemma")}
pipe = stanza.Pipeline(lang=lang, dir="refs", processors=processors,
                       package=None, tokenize_pretokenized=True,
                       use_gpu=False, download_method=None)
with open(f"out/{panel}.forms.jsonl", encoding="utf-8") as source:
    forms = [json.loads(line) for line in source]
with open(f"out/{panel}.{package}.conllu", "w", encoding="utf-8", newline="\n") as out:
    for i in range(0, len(forms), 32):
        batch = forms[i:i + 32]
        doc = pipe(batch)
        assert len(doc.sentences) == len(batch)
        for words, sentence in zip(batch, doc.sentences):
            assert [w.text for w in sentence.words] == words
            for j, w in enumerate(sentence.words, 1):
                print(j, w.text, w.lemma or "_", w.upos or "_", "_",
                      w.feats or "_", "_", "_", "_", "_", sep="\t", file=out)
            print(file=out)
```

Verify the downloaded files before loading weights. The screened
runs below check their inputs, outputs and the aggregate reports.

```bash
set -euo pipefail
checks=validation/peer
awk '$2 ~ /^refs\// && $2 !~ /iahltknesset/ || $2 ~ /\.jsonl$/ {print}' "$checks/peer.sha256" | shasum -a 256 -c -
for panel in ar_padt he wiki; do
  lang=he
  package=iahltwiki_nocharlm
  dir=out/clitics
  input=inputs/peer/$panel.he_iahltwiki.screened.conllu
  if [[ $panel == ar_padt ]]; then
    lang=ar
    package=padt_nocharlm
    dir=out/local
    input=inputs/peer/ar_padt.ar_padt.screened.conllu
  fi
  python out/peer.py "$lang" "$package" "$panel"
  prefix=$panel.$package
  args=(build/crispnlp compare-words "$lang" "inputs/$lang.gguf" "$dir/$lang.clitics"
        "$dir/$lang.words" "$input" "out/$prefix.conllu")
  "${args[@]}" > "out/$prefix.peer.tsv"
  cmp "$checks/$prefix.peer.tsv" "out/$prefix.peer.tsv"
  "${args[@]}" --review > "out/$prefix.review"
  if [[ $lang == ar ]]; then
    "${args[@]}" --case-model out/local/ar.case > out/ar_padt.case.peer.tsv
    cmp "$checks/ar_padt.case.peer.tsv" out/ar_padt.case.peer.tsv
  fi
done
awk '$2 ~ /^out\// {print}' "$checks/peer.sha256" | shasum -a 256 -c -
```
