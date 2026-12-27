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

The integration script also uses jq. The CI job retains the development
reports. Corpus files, packs and fitted weights stay outside Git.

## Inputs and split policy

The [CrispFolio register](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/SOURCES.md)
distinguishes labelled sources, inflection tables and plain texts. Use the
original labelled files for training. The [download script](scripts/fetch.sh)
pins revisions and SHA-256. It never uses the test split for model selection.

| Language | Data | Use |
| --- | --- | --- |
| Hebrew | [IAHLT Knesset](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829) named-entity subset | CoNLL-U train and development files only. Modern parliamentary language. The separate entity files are unused. |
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
build/crispnlp train la my-train.conllu > out/my-la.morph
build/crispnlp evaluate la out/my-la.morph my-dev.conllu
```

Supply ten tab-separated CoNLL-U columns and blank lines between sentences.
The trainer uses ID, FORM, LEMMA, UPOS and FEATS. Keep features in canonical
order. It skips punctuation, symbols, empty nodes, words with missing lemma
or POS, and components of multiword ranges. The runtime has one reading per
surface. Prefixes and clitics need separate evaluation before any projection
to surface features.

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
  [runtime evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/aaa07319c2e602ce5279d93cc890e6021ba1b510/docs/multilingual-corpora.md)
  and [LatinCy notice](https://github.com/CrispStrobe/CrispEmbed/blob/aaa07319c2e602ce5279d93cc890e6021ba1b510/NOTICE.latincy).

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
