# Learned Arabic and Hebrew splits with source offsets

The [clitic decoder](../clitics/README.md) learns expansions of written words. An expansion can restore letters such as the article in Hebrew `בבית` → `ב` + `ה` + `בית`. The middle letter has no interval in that spelling. The component API requires every returned substring to match the original UTF-8 bytes.

## Arabic results

The [Arabic report](learned.json) covers all 1,000 PUD and 680 PADT test sentences. Both comparisons use the existing general Arabic Q8. The extra C++ clitic model was fitted to 5,879 PADT training sentences after screening out 39 empty or duplicate cases and 157 fragment matches. Its size is 51,793,512 bytes. These scores apply to the component output.

| Test set | Native boundary F1 | Learned boundary F1 | Recovered | Lost | Native joint F1 | Learned joint F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD | 93.39% | 95.62% | 686 | 171 | 74.27% | 75.85% |
| PADT | 96.54% | 99.29% | 904 | 68 | 92.80% | **95.21%** |

With `--resolve-names`, PUD joint F1 rose from 77.76% to **79.38%** with learned splits. This adds 382 exact matches at a cost of 124 extra predictions. Of 19,640 correctly bounded intervals, 3,334 still had the wrong tag. Even with the learned partitions, tagging accounts for most remaining errors. On PADT, name resolution reduces the learned result to 93.06%. Leave it off for this reference.

The PADT point estimate exceeds 95% on this in-domain test. It does not establish a lower confidence bound above 95% or equivalent performance on new sources. These metrics do not measure lemmas, morphology, diacritization or the correctness of reconstructed spellings.

## Modern Hebrew results

The [Hebrew report](hebrew.json) pairs the general Hebrew GGUF with the existing modern Hebrew clitic model. The general model alone returns whole words in this view. The new option exposes the predicted literal splits. These comparisons measure that change of output on a segmented reference. They do not measure an improvement to the underlying word tagger.

| Panel | Sentences | Native boundary F1 | Learned boundary F1 | Recovered | Lost | Native joint F1 | Learned joint F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Knesset development | 268 | 61.94% | 97.22% | 2,511 | 32 | 57.51% | 92.05% |
| Wiki development | 348 | 55.90% | 96.06% | 4,537 | 60 | 47.49% | 86.85% |
| HTB test | 491 | 61.73% | 94.67% | 4,513 | 135 | 51.46% | 83.02% |

All 491 HTB sentences survived the exact normalized overlap screen and aligned to the original text. The learned output matched 9,088 tags and spans against 10,862 eligible reference components. It had 11,031 scored predictions. Masked ranges contained another 1,025 predicted components, compared with 500 native tokens. The Knesset and Wiki comparisons required no masking. These results cover modern Hebrew only.

## What changes

With `--learned-splits`, the C++ component view asks the expansion model for a partition of each token. It applies the following rules before optional Arabic article, name and nominal readings.

* Keep the native tags if both models agree on the partition.
* When the learned model joins a native split, return the whole token with its native surface tag.
* When it adds or changes a split, use the learned forms and tags only if the tags are complete and the forms concatenate exactly to the source with valid UTF-8 boundaries.
* Keep the native view if the expansion restores, deletes or changes letters or lacks a tag.

The [document tests](../../tests/document.cpp) cover agreement, joining, missing tags, vowel marks, illegal byte cuts and Arabic names. The [CLI tests](../../tests/clitics.sh) train small Arabic and Hebrew models and check literal splits, restored spellings and missing or disabled model errors.

## Reading the comparison

Each reference component must match the predicted start and end byte. Joint F1 additionally requires the same UPOS. Both use twice the number of matches divided by the sum of prediction and reference counts. A reference range whose component forms do not reproduce the source has no literal component labels. The scorer masks predictions fully contained in such a range. It scores all other predictions, including those crossing a masked edge. Masked ranges and unalignable sentences limit coverage.

A recovered span is a reference interval missing from the native view and present in the learned view. A lost span is the reverse. The checker verifies each learned partition against the corresponding JSON expansion. It also checks parent indices and slices of raw text. In the receipts, `restored` counts all spelling mismatches, including deletions. The decision counts include masked tokens.

### Arabic sources

Use [PADT training and development](../../data/CORPORA.md#arabic-news-research) only under the project's noncommercial research terms. The [Arabic script](../../scripts/check_learned_splits.py) excludes empty training examples and full sentences or contiguous five-word sequences shared with development, PADT test or PUD test. It uses NFKC, case folding, removes combining marks and elongation strokes and extracts word runs from the original text. Only text contributes to this screen. The C++ trainer sees the surviving PADT training annotations. The public report contains aggregate counts and hashes. The restricted fitted model and corpus stay outside the release.

The [test revisions, credits and conventions](../names/README.md#evaluation-design) are the same as in the earlier name comparison. The script requires the native and name-enabled baselines to reproduce both archived reports exactly. These are reused panels. Screening the new fit does not establish independence from the training of the underlying GGUF.

### Hebrew sources

Use the [Knesset and Wiki training sources](../../data/HEBREW-WIKI.md) and the existing [clitic model recipe](../../TRAINING.md#arabic-and-hebrew-clitics). The shorter [fit script](../../scripts/fit_hebrew_splits.sh) verifies both the pooled training file and the resulting model against archived hashes. The two development panels previously informed model selection.

The [Hebrew script](../../scripts/check_hebrew_splits.py) also checks the [UD Hebrew HTB test split](https://github.com/UniversalDependencies/UD_Hebrew-HTB/tree/9c6125f816a5f94e9db7f7e700197b1362e300d0) by Yoav Goldberg, Reut Tsarfaty, Amir More, Shoval Sadde, Victoria Basmov and Yuval Pinter, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The C++ exclusion tool removes exact normalized sentence matches against the pooled fit before scoring HTB. It does not check partial matches or earlier GGUF training.

## Reproduce

Use the [release build and model download](../../README.md#get-started) in a fresh checkout. For byte-identical receipts use [3dab69b](https://github.com/CrispStrobe/CrispNLP/tree/3dab69b79c31ac5628364433e22705e65df9e63c) because the scorer includes a runtime source checksum. The offline checks use Python 3.10+, gguf 0.17.1, PyTorch, NumPy, SciPy and requests. The models run in C++. The two language recipes are independent after this setup.

```sh
set -eu
bash scripts/parity.sh
python3 tests/components.py
python3 tests/fallback.py
git init -q evaluation
git -C evaluation remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C evaluation sparse-checkout init --cone
git -C evaluation sparse-checkout set tools/nlp tools/arabic_nlp docs/validation/nlp/arabic-single-pass
git -C evaluation fetch --filter=blob:none --depth=1 origin 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
git -C evaluation checkout --detach 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
export PYTHONPATH="$PWD/evaluation/tools/nlp:$PWD/evaluation/tools/arabic_nlp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

For Arabic, after reviewing the data terms, run the following.

```sh
bash scripts/fetch.sh padt
python3 evaluation/tools/nlp/fetch_ud.py ar_pud data
python3 evaluation/tools/nlp/fetch_ud.py padt data
python3 scripts/check_learned_splits.py learned.json
cmp learned.json validation/learned-splits/learned.json
```

For modern Hebrew, start with the following.

```sh
bash scripts/fetch.sh he-training
bash scripts/fetch.sh lemma
bash scripts/fit_hebrew_splits.sh
python3 evaluation/tools/nlp/fetch_ud.py he_htb data
python3 scripts/check_hebrew_splits.py hebrew.json
cmp hebrew.json validation/learned-splits/hebrew.json
```
