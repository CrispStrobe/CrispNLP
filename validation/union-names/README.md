# Combining Arabic name classifiers for unknown words

**Use the original pair as the control.** The larger [training sample](../projectable-names/README.md) helped unknown words on Arabic PUD but lost correct noun readings on PUD and IAHLT. Two optional models keep the original noun classifier. Both require the Arabic GGUF. Neither is included in it.

| File | Unknown word decision | Bytes |
| --- | --- | ---: |
| `ar.pair.names` | [Original classifier](../name-pair/README.md) fitted on 79,999 words | 5,020,543 |
| `ar.hybrid.names` | Replace that classifier with one fitted on 239,999 words | 5,014,170 |
| `ar.union.names` | Accept a name when either X classifier accepts it | 7,523,157 |

Both X classifiers use PER, GPE, LOC, ORG and FAC as positive mention types. The larger one uses the new validation filter. Its training sample comes from the same screened source as the smaller one. The two votes are correlated. The extra network uses its own lexical counts and cutoff only on native X. All options preserve the original component eligibility checks and native entity spans.

## POS results

The [aggregate report](union.json) compares each alternative to the original pair on exactly the same raw text. Joint F1 requires the correct UTF-8 start, end and POS. Intervals give the paired difference in percentage points over 2,000 document resamples. Five IAHLT articles supply 2,980 reviewed labels. The PUD and PADT comparisons have 397 and 69 document IDs respectively.

| Panel and alternative | Original | Alternative | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD components, union | 79.04% | 79.15% | 22 | 0 | 8 | 3 | +0.064 to +0.156 |
| PADT components, union | 89.23% | 89.12% | 0 | 29 | 7 | 0 | −0.159 to −0.062 |
| IAHLT words, union | 67.18% | 67.21% | 1 | 0 | 1 | 0 | Five articles |
| PUD with context and learned models, hybrid | 84.96% | 85.01% | 23 | 13 | 13 | 2 | −0.005 to +0.107 |
| PUD with context and learned models, union | 84.96% | **85.08%** | 23 | 0 | 7 | 2 | +0.069 to +0.162 |

The last two rows include [contextual PUD tags](../nominal-context/README.md), [learned splits](../learned-splits/README.md) and [component POS selection](../component-pos/README.md). Enabling built-in ORG as well as the union gave identical aggregate scores. The hybrid lost 13 correct X-to-PROPN decisions made by the original pair. Keeping both classifiers preserved them. The 23 fixes reduced X predictions for proper names from 194 to 171, with 354 NOUN predictions for proper names still unresolved. The union gave 17,475 correct tags out of 19,640 matched components. Exceeding 95% joint F1 at those boundaries requires 19,514, leaving a gap of 2,039.

**Keep name and PUD options off for PADT.** The learned splitter and component selector alone scored 95.36% there. These panels informed the experiment design. The intervals capture sampling variation within the panels and cannot establish generalization after repeated inspection.

## Transfer

On [Al-Ansari passages](../passage-pos/README.md), these are POS accuracies on matching spans. Neither arm uses PUD tags, nominal context or learned splits. Both match the same spans and preserve all original byte offsets.

| Panel | Matched | Pair | Union | Fixed | Lost | Still wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Classical components | 6,266 | 81.10% | 81.25% | 9 | 0 | 8 |
| Modern components | 6,471 | 84.87% | 84.87% | 0 | 0 | 4 |
| Classical words | 3,914 | 75.60% | 75.83% | 9 | 0 | 8 |
| Modern words | 4,628 | 82.71% | 82.71% | 0 | 0 | 4 |

In the screened IAHLT entity test sample, only three of six additional scored proposals fell inside an annotated mention. One more proposal was unscored. This small count and the absence of a modern passage gain argue for keeping the union experimental. Mention membership and reviewed POS are separate measurements.

## File format and checks

The [C++ reader](../../src/name_net.cpp) accepts a `CrispNLP-name-union-1 ar` header followed by three complete single networks in order, first the original nominal model, then the original X model, then the additional X model. The first two networks reproduce the original pair. The hybrid uses the existing pair format. Malformed, nested, incomplete and trailing records must fail.

The [reproduction script](../../scripts/check_union_names.py) checks 8,098 native tokens across 238 screened entity documents. It verifies all 13 disagreements between the two pairs are X versus PROPN and checks the union on every token. A separate 103-input check for each file covers 2,030 tokens in JSON, CoNLL-U and component output, including byte offsets and disabled extensions.

```text
ffe44b374c571a42bbd1aa5850f11b3b4bd3b6015bbd67ae13870bed6e1c8dc4  ar.hybrid.names
d10cb585246dca7b9911995baa53ac8466d2876efe20e5e7b9dc6a4dfb1b6f62  ar.union.names
```

## Reproduce

Build the current revision. Follow the first shell block in the [name recipe](../name-net/README.md#reproduce) for the references and Python environment. The Israeli Association of Human Language Technologies provides the [Arabic entity corpus](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [training exclusions](../name-net/README.md#training-evidence-and-limits), [UD and news credits](../surface-names/README.md#evaluation) and [passage terms](../passage-pos/README.md#reproduce) apply. The general GGUF has prior exposure to IAHLT.

```sh
curl -fsSL --retry 6 https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip -o arabic-audit.zip
python3 scripts/check_union_names.py out/combined
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/combined/ar.union.names --format components 'كتبت ليلى عن تونس.'
```

For the full PUD comparisons, review the [Arabic news research terms](../../data/CORPORA.md#arabic-news-research) first. Use these commands after downloading the passage archive. The PADT-derived files remain separate from the name model.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_union_names.py out/combined --extended
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/combined/ar.union.names --pud-tags=context --learned-splits \
  --clitic-model out/local/learned/ar.clitics --component-pos out/local/learned/ar.component-pos \
  --format components 'كتبت ليلى عن تونس.'
```
