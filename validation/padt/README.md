# Modern Standard Arabic news

[Optional training recipe](../../TRAINING.md#arabic-news) · [Sources](../../data/padt.tsv) · [Digests](SHA256SUMS) · [Credits and terms](../../data/CORPORA.md#arabic-news-research)

This experiment measures complete readings in [UD Arabic PADT news
text](https://universaldependencies.org/treebanks/ar_padt/index.html).
It is separate from the [isolated inflection results](../inflections/README.md)
and [QuranMorph verb projection](../corpora/README.md#arabic-error-analysis).
The downloadable models exclude PADT parameters and text.

## What counts

The training filter excludes three normalized passage overlaps and
keeps 6,072 training passages. Only the pinned training and development
files are used. Existing GGUF exposure cannot be ruled out. The
development results informed model choices.

The analyzer takes reconstructed surface text and predicts boundaries.
Of 30,239 UD words, 8,263 are components of 4,010 multiword ranges.
The printed ranges remain in the input. Their components have no
individual surface targets here. Punctuation, symbols and words missing
a lemma or POS are also excluded. The scorer checks tag and explicit
lemma on 19,076 eligible words and checks joint readings on the 16,883
with annotated features. All 23 alignment misses count as errors.

A complete reading requires the exact span, POS, lemma including vowel
marks, and every grammatical feature. This experiment does not score
clitic decomposition, raw document segmentation, syntax or named
entities. It cannot establish 95% correctness on independent documents.

## Separating the effects

The first comparison fixes the split morphology and ordinary lemma
ranker. The GGUF and fitted POS rows share a [paired report](ar_padt.pos.tsv).
Each subsequent line with a feature model compares against the same
pipeline without that feature pass. The joint decoder alone is a
separate intervention.

| Model | Correct joint | Joint | Exact features | Fixes / losses vs indicated prior |
| --- | ---: | ---: | ---: | --- |
| GGUF tags | 13,124 | 77.73% | 81.02% | Starting point |
| Fitted POS | 13,089 | 77.53% | 80.35% | 309 / 344 vs GGUF |
| [Feature pass on unseen spellings](ar_padt.tsv) | 13,138 | 77.82% | 80.26% | 62 / 13 vs fitted POS |
| [Feature pass on all eligible words](ar_padt.all.tsv) | 13,674 | 80.99% | 83.31% | 1,040 / 455 vs fitted POS |
| [Joint retagging](ar_padt.retag.tsv) | 13,153 | 77.91% | 80.52% | 175 / 111 vs fitted POS |
| [Full joint decoder](ar_padt.joint.tsv) | 13,383 | 79.27% | 81.80% | 1,009 / 715 vs fitted POS |
| [Joint plus unseen](ar_padt.joint.refine.tsv) | 13,431 | 79.55% | 81.73% | 62 / 14 vs full joint |
| [Joint plus all eligible](ar_padt.joint.refine.all.tsv) | 13,739 | 81.38% | 83.58% | 816 / 460 vs full joint |

On the last line the feature pass gains 196 complete noun readings
and 118 adjective readings. Case recall rises by 327 words. Some
attributes regress, including number (25 fewer) and gender (11 fewer).
Only 428 of 1,530 unseen spellings have complete readings. Even perfect
features could reach only 15,309 of 16,883 (90.68%) with this tagger
and lemma model.

## Predicting vocalized headwords

All four runs use the full joint decoder. Each row gives the source of
the **initial** POS tags. The decoder can still change them. The last
two columns compare the same predictions before and after the feature
pass on all eligible words. POS and lemma scores use all 19,076 targets.
Feature and joint scores use 16,883.

| Initial tags | Lemma ranker | POS | Lemma | Exact features | Joint before | Joint after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fitted | [Standard](ar_padt.joint.refine.all.tsv) | 93.86% | 90.41% | 83.58% | 79.27% | 81.38% |
| Fitted | [Vocalized](ar_padt.vocalized.tsv) | 93.86% | 91.55% | 83.74% | 80.15% | 82.21% |
| GGUF | [Standard](ar_padt.native.tsv) | 94.95% | 90.68% | 84.58% | 79.41% | 82.14% |
| GGUF | [Vocalized](ar_padt.native-vocalized.tsv) | 94.95% | 92.04% | 84.87% | 80.45% | **83.20%** |

With GGUF tags, learning vowel positions raises correct lemmas by 259.
The complete reading count on unseen spellings rises from 471 to 671,
while the count on seen spellings falls by 21. The final feature pass
corrects 893 complete readings and loses 429. Overall the strongest
combination gets 14,047 correct, 923 more than the starting point.

A strict development score above 95% requires 1,992 more complete
readings. There are 614 boundary or POS errors, 665 further lemma
errors and 1,557 further feature errors. With fixed POS and lemma
even perfect features would reach only 92.42%.

After running the [research recipe](../../TRAINING.md#arabic-news),
reproduce this configuration with the GGUF providing the initial tags.

```sh
stem=out/local/ar_padt
build/crispnlp analyze ar --model inputs/ar.gguf --morph "$stem.morph" \
  --lemma-model "$stem.vocalized.lemma" --joint-model "$stem.joint" \
  --paradigm-model "$stem.paradigm" --paradigm-all 'أعلنت الحكومة نتائج الاجتماع.'
```
