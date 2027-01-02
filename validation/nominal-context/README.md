# Context for Arabic nominal readings

The [previous PUD run](../name-pair/README.md) left 290 components tagged ADJ where the reference called for NOUN. Among the 85 correct tags lost in the earlier [PUD tag projection](../pud-tags/README.md), 80 came from changing verbs to auxiliaries with learned splits. This comparison tests a refinement with the existing general Arabic GGUF. It changes no model file.

## Adding context to the PUD convention

The [general model report](general.json) and [learned model report](extended.json) compare `--pud-tags` with `--pud-tags=context`. Both columns require the correct UTF-8 start, end and POS. The last column gives the paired 95% interval for the difference in percentage points, from 2,000 resamples of 397 PUD or 69 PADT document IDs. The five IAHLT articles supply 2,980 reviewed labels. Changes outside scored intervals are counted separately.

| Panel | Plain PUD tags | With context | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD components | 76.95% | 78.21% | 299 | 41 | 16 | 2 | 1.073 to 1.439 |
| PUD words | 64.63% | 65.77% | 258 | 35 | 12 | 3 | 0.971 to 1.320 |
| PUD components, built-in ORG | 80.82% | 82.08% | 299 | 41 | 16 | 2 | 1.073 to 1.439 |
| PUD words, built-in ORG | 68.70% | 69.84% | 258 | 35 | 12 | 3 | 0.971 to 1.320 |
| PADT components | 90.33% | 89.79% | 25 | 167 | 2 | 4 | −0.627 to −0.427 |
| PADT words | 92.37% | 91.87% | 16 | 134 | 3 | 0 | −0.591 to −0.401 |
| IAHLT words | 65.91% | 65.84% | 4 | 6 | 0 | 2 | Five articles |
| PUD with learned models | 83.68% | 84.96% | 304 | 41 | 16 | 4 | 1.095 to 1.459 |
| PADT with learned models | 92.64% | 92.09% | 25 | 172 | 2 | 3 | −0.643 to −0.442 |

Built-in ORG means `--resolve-names=per-loc-org` with the general GGUF alone. Both learned comparisons use the [learned splitter](../learned-splits/README.md) and [component POS selector](../component-pos/README.md). Only the learned PUD comparison also uses the [paired name classifier](../name-pair/README.md). On PADT keep the PUD and name options off. Its score with learned splits and POS selection alone is 95.36%.

### Which changes mattered?

Each cell gives fixes / losses. The AUX to VERB column counts verbs that the original PUD projection would have changed to AUX.

| Panel | ADJ to NOUN | ADJ to ADV | NOUN to ADV | AUX to VERB |
| --- | ---: | ---: | ---: | ---: |
| PUD components, built-in ORG | 125 / 27 | 18 / 0 | 120 / 13 | 36 / 1 |
| PADT components | 8 / 104 | 0 / 19 | 0 / 40 | 17 / 4 |
| PUD with learned models | 124 / 27 | 18 / 0 | 120 / 13 | 42 / 1 |

The learned PUD configuration now has 17,452 correct tags on 19,640 matched components. Keeping its boundaries fixed, exceeding 95% requires 19,514 correct, a gap of **2,062**. ADJ predictions with a NOUN reference fell from 290 to 166. The reverse error rose from 79 to 106. A further 354 NOUN predictions should be PROPN.

## Using context without PUD tags

The [scorer](../../scripts/check_nominal_context.py) also compares the general GGUF alone with `--nominal-context`. No names, learned models or PUD conventions are active. These are joint span and POS F1 scores. PADT loses 155 net correct components, including 104 correct adjective readings changed to nouns.

| Panel | General GGUF | With context | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| PUD components | 74.27% | 75.36% | 263 | 40 |
| PADT components | 92.80% | 92.22% | 8 | 163 |
| IAHLT words | 64.77% | 64.83% | 4 | 2 |

### Al-Ansari passages

This table measures **POS accuracy on common spans** in [37 classical and 26 modern passages](../passage-pos/README.md). Word and component views have different denominators. The scorer checks the baseline counts and span coverage against all ten previously evaluated text IDs. Each row adds only `--nominal-context` to the indicated settings. Built-in names use `--resolve-names`, paired names add the two-network classifier. The three groups use the same segmentation.

| Other settings | Panel | Matched | Before | With context | Fixed | Lost | Still wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Built-in names | Classical components | 6266 | 80.15% | 80.45% | 23 | 4 | 5 |
| Built-in names | Modern components | 6471 | 84.78% | 84.72% | 22 | 26 | 12 |
| Built-in names | Classical words | 3914 | 74.09% | 74.30% | 11 | 3 | 1 |
| Built-in names | Modern words | 4628 | 82.56% | 82.37% | 14 | 23 | 5 |
| Paired names | Classical components | 6266 | 81.10% | 81.41% | 23 | 4 | 5 |
| Paired names | Modern components | 6471 | 84.87% | 84.81% | 22 | 26 | 12 |
| Paired names | Classical words | 3914 | 75.60% | 75.80% | 11 | 3 | 1 |
| Paired names | Modern words | 4628 | 82.71% | 82.52% | 14 | 23 | 5 |
| Built-in names and PUD tags | Classical components | 6266 | 78.57% | 79.35% | 53 | 4 | 5 |
| Built-in names and PUD tags | Modern components | 6471 | 83.85% | 83.99% | 35 | 26 | 12 |
| Built-in names and PUD tags | Classical words | 3914 | 72.13% | 72.79% | 29 | 3 | 1 |
| Built-in names and PUD tags | Modern words | 4628 | 81.37% | 81.35% | 22 | 23 | 5 |

With PUD tags off, adding context gained 19 net correct classical components across five texts, including seven in history and six in hadith. On modern components, the gains in culture and economics were outweighed by losses in health, law and technology. The same changes occurred with either name resolver. **Leave PUD tags off for these passages.** Even after the copula changes, built-in names with PUD tags and context still trail built-in names alone in all four comparisons.

## How the rules were chosen

We inspected native component tags, neighboring tags and the predicted dependency relation of each written parent on previously scored PUD and PADT sentences. The counts below refer to the general GGUF before auxiliary models or PUD conventions. Each count requires an exact reference interval. Other reference tags are omitted from this diagnostic.

| Native prediction and local evidence | PUD gold NOUN | PUD gold ADJ | PADT gold NOUN | PADT gold ADJ |
| --- | ---: | ---: | ---: | ---: |
| ADJ, all | 306 | 1,865 | 111 | 2,785 |
| ADJ, previous component ADP | 104 | 40 | 7 | 95 |
| ADJ, parent relation amod | 42 | 1,181 | 25 | 1,583 |
| ADJ, next component a pronominal suffix | 6 | 2 | 1 | 5 |

Among verbs the original PUD option changed to AUX, 27 of the cases before ADP had a VERB reference and one had AUX. Before another verb, 57 had AUX and none had VERB. The [PUD auxiliary](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-AUX.html) and [adverb inventories](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-ADV.html) also informed the design.

**PUD and PADT informed these choices.** The measurements are exploratory. Their intervals do not account for choosing rules on the same panels. The other references were previously inspected as well. A fresh, independently reviewed sample is necessary before claiming generalization.

## Decoder behavior

The [C++ implementation](../../src/document.cpp) accepts `--nominal-context` on its own. Combining this with `--pud-tags` is equivalent to `--pud-tags=context`. The combined setting retains the earlier pronoun, quantifier and particle conventions. It consults the neighboring predictions before applying these rewrites, within one sentence.

* An ADJ can become NOUN immediately after ADP, with a following pronominal suffix in the same word, or as a definite predicted subject without an immediately preceding noun, proper noun, unknown or adjective. A four-letter form starting with أ is protected from this change to avoid rewriting elatives such as أكبر. This spelling heuristic also excludes other words.
* NOUN or ADJ can become ADV in selected date, quantity and lexical expressions. For example, عام followed by a three- or four-digit year is eligible unless preceded by ADP. The number check accepts ASCII, Arabic-Indic and Eastern Arabic-Indic digits. The weekday check uses يوم and the following day name.
* With both options, a verb in the earlier copula list retains VERB before ADP or هناك. Other listed verbs still become AUX. Neither rule resolves all uses of كان.

The written path reads complete words. It cannot see a suffix as a separate neighbor. The component path uses the requested literal partition, after optional name resolution and POS selection. The parent dependency relation remains the one predicted on the written word. Exact spellings, intervals, heads and native predictions remain available.

## Reproduce

Follow the [build instructions](../../README.md#get-started) and the first shell block in the [Arabic name recipe](../name-net/README.md#reproduce) for the reference tools, Python environment and UD downloads. Use [f8760c2](https://github.com/CrispStrobe/CrispNLP/tree/f8760c260a80843ef0ceb07484617c0d1251d377) to reproduce the archived C++ source checksum. The [source terms for Arabic UD and IAHLT](../surface-names/README.md#evaluation) and the [Al-Ansari reference terms](../passage-pos/README.md#reproduce) apply.

```sh
curl -fsSL --retry 6 https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip -o arabic-audit.zip
python3 scripts/check_nominal_context.py general.json --archive arabic-audit.zip
```

For the additional comparisons review the [Arabic news research terms](../../data/CORPORA.md#arabic-news-research) first. This run rebuilds the paired name model, learned splitter and calibrated selector and verifies the archived models before scoring.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_nominal_context.py extended.json --extended --archive arabic-audit.zip
```
