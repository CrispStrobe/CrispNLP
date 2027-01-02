# Arabic names beyond people and places

The [first neural name model](../name-net/README.md) learned from mentions of people, geopolitical entities and locations in the IAHLT Arabic corpus. It added noun readings, but its validation threshold disabled all additional X decisions. That training target counted organizations and facilities as negatives. Both can contain proper names.

This experiment compares two extensions. The general GGUF, the original person and place resolver, and the original classifier weights remain unchanged.

## Results

The [built-in ORG comparison](org.json) starts with the existing person and location resolver. The [pair comparison](pair.json) starts with the original neural name model. Both columns require the correct source byte interval and UPOS. The last column gives the paired 95% interval for the difference in percentage points, resampling 397 PUD or 69 PADT document IDs 2,000 times.

| Change | Panel | Before | After | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Built-in ORG | PUD | 77.76% | 78.14% | 77 | 0 | 2 | 4 | 0.269 to 0.495 |
| Built-in ORG | PUD with PUD tags | 80.45% | 80.82% | 77 | 0 | 2 | 4 | 0.269 to 0.495 |
| Built-in ORG | PADT | 90.66% | 90.55% | 0 | 30 | 3 | 2 | −0.169 to −0.067 |
| Built-in ORG | IAHLT written words | 66.98% | 67.01% | 1 | 0 | 0 | 1 | Five articles |
| Pair | PUD | 78.21% | 79.04% | 170 | 0 | 14 | 9 | 0.673 to 0.994 |
| Pair | PUD with PUD tags | 80.89% | 81.72% | 170 | 0 | 14 | 9 | 0.673 to 0.994 |
| Pair | PUD with PUD tags, learned splits and POS selection | 82.87% | 83.68% | 169 | 1 | 13 | 7 | 0.658 to 0.983 |
| Pair | PADT | 89.61% | 89.23% | 0 | 101 | 31 | 3 | −0.481 to −0.288 |
| Pair | IAHLT written words | 67.05% | 67.18% | 4 | 0 | 2 | 1 | Five articles |

**Choose the annotation convention first.** Leave all name options off for PADT. Its general component F1 is 92.80%, reaching [95.36% with learned splits and calibration](../component-pos/README.md). On [Al-Ansari passages](../passage-pos/README.md), the pair helped most on classical material with PUD tags off.

In the learned PUD comparison, 169 additional native X decisions became correct. One previously correct ADJ was lost because name resolution takes precedence over the component selector that would have supplied ADJ. There are now 17,189 correct labels. At fixed boundaries, 2,325 more correct tags are needed to exceed 95%. The largest remaining confusions are NOUN instead of PROPN (350), ADJ instead of NOUN (290) and X instead of PROPN (194).

### Mention membership

Of 881 eligible validation X examples, the second network accepted 206 at a threshold of 0.406246871. Of those, 176 fell within annotated mentions. In 238 screened entity test documents, the paired classifier added 153 scored written proposals, 131 inside mentions (85.62%). The built-in ORG option added 88, with 83 inside (94.32%). Each comparison had one further unscored change. The lower coverage of built-in ORG comes with a higher observed fraction inside mentions. These counts do not measure POS precision.

The combined file is 5,020,543 bytes. The original network and the new network each reproduced their individual training digests. Both options were also checked across 103 CLI inputs with 2,030 written tokens, including JSON, CoNLL-U, literal components and disabled extensions.

```text
b202d05442aaeb5793458a4ae106ae982c8a64d85cd44a0993135624b4484a07  ar.pair.names
```

## Two ways to handle unknown words

1. **General GGUF alone.** `--resolve-names=per-loc-org` accepts native organization predictions in addition to people and locations. A mention must exactly cover the written token. The original tag must be X. A literal split must have exactly one X component. The component must have at least two Arabic letters after normalization. This option leaves the entity output intact.
2. **Paired classifier.** `--resolve-names --name-model out/name-pair/ar.pair.names` uses the original network for NOUN and a second network for X. Both use the same architecture and sentence sample. For the second network the positive classes are PER, GPE, LOC, ORG and FAC. It can therefore propose a name even when the native entity detector has no exact mention. Existing PER and LOC decisions retain precedence. We leave the built-in ORG extension off for this comparison.

The [C++ loader](../../src/name_net.cpp) chooses the network and its spelling index by the native written tag. It computes one set of features and one network score per eligible, uncovered word. The input file starts with `CrispNLP-name-pair-1 ar` and contains the complete original model followed by the broader model. The same loader accepts a single model. It rejects nested pairs, incomplete records and trailing data. The [projection](../../src/document.cpp) protects native adjectives, clitics and the source byte ranges. A neural X proposal needs a unique eligible X component when a word splits.

## Data and limits

Both networks use the [IAHLT Arabic entity annotations](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) by the Israeli Association of Human Language Technologies under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [training recipe and exclusions](../name-net/README.md#training-evidence-and-limits) apply. The two fits use 79,999 sampled training words and 12,528 validation words each. The new fit requires at least 20 additional predictions with at least 85% annotated mention membership on validation. That fraction measures weak supervision. A mention can include a common word. We measure the actual POS changes separately.

An initial broader fit informed the decision to build the pair and investigate the native ORG option. The entity and POS panels have been inspected before. These checks are exploratory and do not establish precision on new documents. The general GGUF has prior exposure to IAHLT training material. Keep the [UD and IAHLT terms](../surface-names/README.md#evaluation) and the [PADT research terms](../../data/CORPORA.md#arabic-news-research) for the corresponding sources. Only the learned component evaluation needs the PADT-trained auxiliary models.

## Reproduce

Build [0ef7fd9](https://github.com/CrispStrobe/CrispNLP/tree/0ef7fd9f6b53794015eef2d6f521ed174ef60c01) to match the archived source checksums. Follow the [standard instructions](../../README.md#get-started). Use the first shell block in the [original name recipe](../name-net/README.md#reproduce) for the evaluation tools and reference files. Keep that CrispNLP checkout. The training scripts invoke the C++ trainer, verify the original model and check both sets of sentence IDs and forms.

```sh
python3 scripts/check_org_names.py org.json
python3 scripts/check_name_pair.py out/name-pair
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/name-pair/ar.pair.names --format components 'كتبت ليلى عن تونس.'
```

For the additional component comparisons, review the research terms linked above and run the following in a fresh workspace. Keep restricted models separate from the pair.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_name_pair.py out/name-pair --extended
```
