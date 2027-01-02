# Arabic component boundary repair in one GGUF

The [earlier classifier](../news-pos/README.md) could only correct POS when the model already produced the right span. With `--news-splits`, the C++ decoder can also separate a prefix or suffix, or rejoin components inside a written word. This improves the single-file PUD score by **2.32 percentage points** with built-in names and contextual tags. The added weights increase the previous news GGUF by 723,296 bytes.

## Results on original text

Each pair in the [report](splits.json) uses the same GGUF with news POS enabled. Only the second run activates boundary repair. An exact match requires the same start byte, end byte and tag. On the partially aligned references we count correct predictions against **all aligned labels**, including any missed spans in the denominator. The Al-Ansari [passage comparison](../passage-pos/README.md) uses coarse tags.

| Reference | Aligned labels | Matching spans before → after | Correct before → after | Correct gained | Correct lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAHLT development | 1,592 | 1,461 → 1,501 | 1,412 → 1,452 | 41 | 1 |
| IAHLT test | 2,407 | 2,213 → 2,285 | 2,096 → **2,165** | 73 | 4 |
| IAHLT test with names and context | 2,407 | 2,213 → 2,285 | 2,071 → 2,140 | 73 | 4 |
| Classical passages | 6,694 | 6,266 → 6,328 | 5,039 → 5,107 | 98 | 30 |
| Modern passages | 6,895 | 6,471 → 6,605 | 5,480 → 5,603 | 135 | 12 |

On the five IAHLT test articles the share of aligned labels recovered with the correct POS rose from **87.08% to 89.95%**. The net gains by increasing article size were 3, 15, 8, 20 and 23. Of the original 194 missed intervals, 107 belonged to written words fully covered by reference labels and 87 to partially covered words. The new decoder gained 76 matches and lost four. It still missed 122 spans and assigned the wrong tag to 120 matches. Conditional POS accuracy rose from 94.71% to 94.75% on different sets of matches. The five articles are a small sample. The general GGUF has seen related news.

## Transfer to Arabic UD

For [UD](../names/README.md#evaluation-design) the scorer counts predicted components too. The paired 95% intervals are differences in joint F1 in percentage points, recalculated for each of 2,000 resamples with replacement of the 397 PUD or 69 PADT document IDs. These panels have been inspected before and measure development progress.

| Setting | Span F1 before → after | Joint F1 before → after | Correct gained | Correct lost | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| PUD | 93.39% → 95.75% | 80.18% → **82.55%** | 692 | 40 | +2.09 to +2.65 |
| PUD with names and context | 93.39% → 95.75% | 83.13% → **85.44%** | 692 | 45 | +2.04 to +2.60 |
| PADT | 96.54% → 97.21% | 86.94% → 87.39% | 377 | 119 | +0.17 to +0.68 |

PUD gained 738 spans and lost 61. The largest gains were 257 adpositions and 251 nouns. The decoder also lost 24 noun and 11 proper name spans. The number of predictions increased from 20,210 to 20,613 against 20,747 reference components. With `--resolve-names=per-loc-org --pud-tags=context`, 17,670 predictions match both span and POS. The [larger configuration](../news-pos/README.md) still scores 85.80% joint F1 using three additional models.

**Keep both news options off for PADT.** The general GGUF alone reaches 92.80% joint F1 there. Boundary repair recovers some of the loss under news POS. The PADT scorer also ignores 1,322 predictions in masked regions after repair, up from 934 before it.

## Training and inference

Use the [same screened IAHLT Arabic morphology sample](../news-pos/README.md#reproduce) for both classifiers. The [source](https://github.com/IAHLT/Arabic-Morphology-IAHLT/tree/2ce98cc1671ceac70e6db0af37068f3ca393e64c) from the Israeli Association of Human Language Technologies uses Stanza annotations with human review. Keep derived models separate and respect the [CC BY-NC-SA 4.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). The [preparation code](../../scripts/check_news_pos.py) aligns annotations with literal text and screens for overlap. This protects the new fit. The general GGUF has its own training history.

The [C++ trainer](../../src/news_pos.cpp) keeps the original tag classifier. It also learns whether to cut between adjacent letters and how to tag a newly formed component. Only written words covered end to end by contiguous training labels supply boundary examples. Each classifier uses eight passes of softmax training and quantized weights. The two new classifiers each use 16,384 feature buckets. Evidence includes spelling, position, the native segmentation, predicted word POS and dependency relation, exact entity matches and neighboring POS within the sentence.

On the four development articles the trainer chooses separate thresholds for adding and removing boundaries. Each direction must fix at least three decisions and twice as many as it breaks. The trainer maximizes fixes minus losses, keeping equal scores together. A zero threshold disables the direction. At inference each gap sees the original context. The decoder preserves every surviving component and its final POS. It can only edit words of 2–32 basic Arabic letters (U+0621–063A and U+0641–064A). Vowel marks, elongation, digits and mixed scripts prevent edits. Original byte offsets, written tokens and native analyses stay intact.

## Reproduce

Follow the [POS preparation instructions](../news-pos/README.md#reproduce) through the download of `arabic-audit.zip`. Use a fresh output directory and install `gguf==0.17.1` for the Python packaging checks. The [scorer](../../scripts/check_news_splits.py) trains and packs the C++ model, records the model digests before evaluation and compares outputs on original text.

```sh
python3 scripts/check_news_splits.py out/splits
cmp validation/news-splits/splits.json out/splits/splits.json
build/crispnlp analyze ar --model out/splits/ar.boundaries.gguf --format components \
  --news-pos=embedded --news-splits 'كتبت ليلى عن تونس.'
```

To repeat just the C++ fit and export after preparing the TSV files, use a fresh destination for the GGUF.

```sh
build/crispnlp train-news-pos ar inputs/ar.gguf out/splits/train.tsv out/splits/dev.tsv \
  --boundaries > ar.boundaries
build/crispnlp pack-news-pos ar inputs/ar.gguf ar.boundaries ar.boundaries.gguf
cmp ar.boundaries.gguf out/splits/ar.boundaries.gguf
```

Alternatively use `--model inputs/ar.gguf --news-pos ar.boundaries --news-splits`. The two load paths must yield byte-identical component JSON on 146 test and 1,000 PUD sentences. Without `--news-splits` both news POS settings must reproduce the [prior digests](../news-pos/pack.json). Version 1 classifiers still support POS alone. Version 2 adds the boundary thresholds, gap weights and piece tag weights. The loader rejects an incomplete model. Keep `--split-articles` and `--learned-splits` off in this mode.

The fit used 54,679 training gaps and 16,668 components. Calibration used 4,125 gaps and 1,230 components. The integer margins were 7,108 to add and 13,534 to remove. The 2,806,426-byte classifier contains the unchanged first version of the POS weights. Packing preserves all 45 original tensor descriptors and the complete tensor data section. The new GGUF occupies 15,776,992 bytes.

```text
b53975410e8b788077f885ddf892b7c2d9ffa036d3e4b551dc4883e23323cc54  ar.boundaries
3cc0dfddaf09cd506615311b656abdb2b6029f356fe9c485ebf614903cb5a81a  ar.boundaries.gguf
```
