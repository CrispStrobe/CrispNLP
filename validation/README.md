# Development results, 27 December 2026

[Counts and SHA-256 digests](2026-12-27.json) · [Training sources and terms](../TRAINING.md) · [Model manifest](../data/models.tsv)

The [filtered run](https://github.com/CrispStrobe/CrispNLP/tree/c8848d916fe2d8ddfdb5cf552cdd30d491bfa625)
used the [pinned runtime](https://github.com/CrispStrobe/CrispEmbed/tree/639e6d40d1c65d539fc3c35358f1fb2e495126bc)
with its default decoder on Linux x86-64, GCC 13.3. All four CTest
contracts passed. The two-copy demo passages produced byte-identical
JSON from `crisp-ar` and `crispnlp analyze --format native` in all five
languages. Batched analysis with optional readings, rules and the four
CrispFolio dictionaries preserved the original documents. A second fit
reproduced the exact bytes of all five morphology and three entity models.

## Named entities

Each correct prediction must match the complete reference span and
class. The native baseline emits individual tokens. The optional
sequence model can predict multiword spans. Both use the same text.
The evaluation excludes manual overrides.

| Development source | Reference spans | Native F1 | Sequence F1 | Sequence precision | Sequence recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arabic IAHLT | 11,261 | 25.24% | 75.84% | 82.92% | 69.88% |
| Hebrew IAHLT Knesset | 146 | 38.38% | 54.78% | 75.00% | 43.15% |
| Persian MultiCoNER | 822 | 7.03% | 49.60% | 73.80% | 37.35% |

The largest remaining issue for Persian and Hebrew is recall. The
Persian model found 307 of 822 mentions and the Hebrew model found 63
of 146. These labels include projected classes. Hebrew expands to the
printed token, and Persian counts groups as organizations. Keep the
sequence model optional. The results describe these development domains.
They do not estimate accuracy on historical prose, independent annotated
books or the original test splits.

## Morphology

The identity baseline copies the input form. Lemma accuracy uses that
fallback for abstentions. In the actual API, an unresolved lemma stays
empty. Coverage counts an explicit prediction. The pipeline predicts
both boundaries and POS on reconstructed input with no dictionary.

| Development source | Words | Identity | Lemma with supplied POS | Pipeline lemma | Pipeline coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greek MACULA, three books | 20,244 | 15.73% | 91.56% | 90.01% | 93.25% |
| Hebrew IAHLT Knesset | 2,439 | 61.66% | 86.35% | 84.99% | 78.93% |

| Feature targets | Exact bundle with supplied POS | Pipeline exact bundle | Pipeline POS, lemma and bundle all correct |
| --- | ---: | ---: | ---: |
| Greek, 17,265 | 84.11% | 82.99% | 81.59% |
| Hebrew, 1,810 | 64.25% | 61.27% | 60.33% |

All scored Greek spans aligned. Ten Hebrew words failed byte alignment
and counted as misses. Multiword components and punctuation are outside
the scored set. Greek uses a subset of MACULA feature values on
space-separated words. Latin, Arabic and Persian morphology uses
small starter tables and has no independent accuracy estimate.

## Split audit

The [first fit](https://github.com/CrispStrobe/CrispNLP/tree/cff244d093a50ba994768019e177df97f9b5d6bd)
kept the official partitions. Some passages appeared in both. The
[exclusion step](../tools/exclude.h) removed matching training rows by
whole normalized token sequence. Reapplying it to the resulting five
training inputs removed zero rows and produced identical bytes. The
development sets stayed fixed, including any repeated passages within
them. The comparison cannot detect partial quotations or near duplicates
and does not change the original GGUF training.

| Training input | Removed for overlap | Remaining | Then excluded for token or sentence alignment |
| --- | ---: | ---: | ---: |
| Greek morphology | 12 | 5,533 | 0 |
| Hebrew morphology | 5 | 991 | 0 |
| Arabic entities | 7 | 22,926 | 3,584 |
| Hebrew entities | 5 | 991 | 0 |
| Persian entities | 36 | 16,285 | 96 |

Removing these examples reduced correct Persian mentions from 313 to 307
and increased correct Arabic mentions from 7,857 to 7,869. Hebrew stayed
at 63. The Greek pipeline got 18,221 lemmas right after filtering, down
from 18,224. Hebrew stayed at 2,073. Both runs are in the JSON receipt.

To reproduce, build the targets in the [quick start](../README.md#get-started)
and run the [training and evaluation commands](../TRAINING.md). Compare
`out/*.metrics.tsv` and `shasum -a 256 out/*.morph out/*.ner` with the
filtered revision in the receipt. The source digests and metrics refer to
the specified runtime and inputs only.
