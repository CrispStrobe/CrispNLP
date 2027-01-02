# Arabic news POS calibration by article

The [earlier single-file model](../news-splits/README.md) learned nine types of tag correction using four development articles. Holding out groups of training articles provides evidence for nine more types of correction and lowers six existing thresholds. This adds 128 bytes to the packed GGUF. No extra inference pass is needed.

## Results on original text

The [evaluation](crossfit.json) compares identical component spans, with news POS and boundary repair enabled in both runs. Only the thresholds differ. All test sentences go through the C++ tokenizer and analyzer. IAHLT annotations provide a partial reference. The scorer records changes outside that reference as unscored.

| IAHLT panel | Aligned labels | Matching spans | Correct before → after | Fixed | Lost | Still wrong after a change | Unscored changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, four articles | 1,592 | 1,501 | 1,452 → 1,458 | 6 | 0 | 1 | 6 |
| Test, five articles | 2,407 | 2,285 | 2,165 → **2,184** | 19 | 0 | 5 | 7 |
| Test with built-in names and contextual PUD tags | 2,407 | 2,285 | 2,140 → 2,149 | 9 | 0 | 5 | 6 |

On the five test articles without PUD options, POS accuracy on matching intervals rose from 94.75% to **95.58%**. The gains were 0, 6, 5, 5 and 3 correct tags by increasing article size. The share of **all aligned labels** recovered with the right tag rose from 89.95% to **90.74%**. There are still 122 missing intervals and 101 incorrect tags. To exceed 95% on this measure requires 2,287 correct predictions, 103 more than today. Even perfect POS on the current 2,285 matches would fall short.

Common nouns and proper names account for 30 of the remaining 101 POS errors, including 17 predictions of NOUN for PROPN and 13 in the reverse direction. A further 20 involve common nouns and adjectives. The [full breakdown](crossfit.json) lists predicted tag followed by reference tag under `remaining`. Under `changes` it lists old prediction followed by new prediction.

## Transfer across conventions

The table measures joint span and POS F1. Paired 95% intervals are differences in percentage points over 2,000 resamples with replacement of 397 PUD or 69 PADT document IDs. These are development results on previously inspected panels.

| Arabic UD setting | Before | After | Fixed | Lost | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| PUD | 82.55% | **84.04%** | 347 | 39 | +1.30 to +1.69 |
| PUD with names and contextual tags | 85.44% | **85.85%** | 105 | 22 | +0.29 to +0.52 |
| PADT | 87.39% | 86.21% | 18 | 335 | −1.35 to −1.02 |

For PUD, add `--resolve-names=per-loc-org --pud-tags=context`. This yields 17,753 correct predictions against 20,747 reference and 20,613 predicted components. The single-file score is now close to the [earlier 85.80% setting with three additional files](../news-pos/README.md#transfer-across-annotation-conventions). The intervals above compare the two single-file configurations only.

With the PUD options, the new X to PROPN and X to PRON decisions gained 23 and 18 correct tags respectively. The additional VERB to AUX decisions lost nine and fixed none. Without PUD options, the additional VERB to AUX decisions fixed 69 and lost 25. Rules that help the general news setting can interfere with contextual decisions. The largest remaining PUD error with context is NOUN for PROPN (580 instances), followed by SCONJ for ADP (189).

**Keep news options off for PADT**, where the general GGUF gives 92.80%. On [Al-Ansari passages](../passage-pos/README.md) with coarse tags, 25 fixes and 25 losses left the classical score at 5,107 correct on 6,328 matches. Modern passages fell from 5,603 to 5,591 correct on 6,605 matches, with 29 fixes and 41 losses.

## How calibration works

The [C++ trainer](../../src/news_pos.cpp) uses the same [screened IAHLT Arabic morphology data](../news-pos/README.md#data-and-alignment) and [boundary model](../news-splits/README.md) as before. It assigns training articles to four groups, largest first by number of usable POS examples. Each article goes to the group with the fewest examples so far. For each group the trainer fits a temporary POS classifier on the other three and records the proposed correction, integer margin and change in correctness for each eligible example in the held-out group. It never uses the five test articles for calibration.

The final classifier still fits on all 32 training articles. First the trainer computes the usual thresholds on the four development articles. Then it checks whether the held-out predictions support additional changes for each original and proposed POS pair. The [selection code](../../src/news_calibration.h) ignores decisions already covered by an existing threshold. It evaluates tied scores together. A candidate must meet all of these conditions.

- Correct at least four errors across the held-out groups and fix at least twice as many as it breaks.
- Gain more correct tags than it loses in at least two groups.
- Avoid any net loss among the additional changes on the separate development articles.

The selected cutoff maximizes extra fixes minus losses across the groups. Ties favor the higher cutoff. If no candidate qualifies, the old behavior stays in place. The temporary classifiers are discarded. The shipped model only needs the selected thresholds. The existing GGUF loader and C++ analyzer need no new inference options.

## Reproduce

Follow the [IAHLT input preparation](../news-pos/README.md#reproduce) through the download of `arabic-audit.zip`. Install `gguf==0.17.1` for the Python packaging checks. The [scorer](../../scripts/check_news_crossfit.py) trains both variants in C++, verifies the original classifier hash, compares all model records except thresholds, checks the packed tensor payload and records model digests before scoring. It also checks for a byte-identical result from the separate and embedded classifier on 146 test and 1,000 PUD sentences. Choose a fresh directory.

```sh
python3 scripts/check_news_crossfit.py out/crossfit
cmp validation/news-crossfit/crossfit.json out/crossfit/crossfit.json
build/crispnlp analyze ar --model out/crossfit/ar.crossfit.gguf --format components \
  --news-pos=embedded --news-splits 'كتبت ليلى عن تونس.'
```

To repeat the C++ training and export alone, use the same prepared TSV files and a new destination.

```sh
build/crispnlp train-news-pos ar inputs/ar.gguf out/crossfit/train.tsv out/crossfit/dev.tsv \
  --boundaries --crossfit > ar.crossfit
build/crispnlp pack-news-pos ar inputs/ar.gguf ar.crossfit ar.crossfit.gguf
cmp ar.crossfit.gguf out/crossfit/ar.crossfit.gguf
```

The [source annotations](https://github.com/IAHLT/Arabic-Morphology-IAHLT/tree/2ce98cc1671ceac70e6db0af37068f3ca393e64c) come from the Israeli Association of Human Language Technologies under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep derived research weights separate from general releases. The screen applies to the correction model. The underlying GGUF has prior exposure to related news. Five articles provide limited evidence of generalization.

The held-out groups covered 4,227, 4,226, 4,191 and 4,179 of the 16,823 eligible training examples. The classifier occupies 2,806,556 bytes. The packed file occupies 15,777,120 bytes and preserves all 45 original tensors.

```text
32d4e5a3c9902819e53f2504d439026d00917f95822ce32cb7630b30198cb404  ar.crossfit
aa45bafd3c20d2e3533c2e216e0c1ec477860cc79c58df73cfdfeb26383ffc95  ar.crossfit.gguf
```
