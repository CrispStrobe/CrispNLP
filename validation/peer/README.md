# Word readings on the same predicted segmentation

CrispNLP chooses the printed token boundaries and clitic expansions
from text. Stanza receives only those predicted forms, one list per
reconstructed passage. The [C++ comparison](../../TRAINING.md#comparing-word-readings)
checks every ID and spelling, including punctuation, before it scores
either analyzer. Neither system can recover credit for individual
words of a wrong expansion. The [scoring rules](../words/README.md#scoring)
and [frozen word decoder](../words/README.md) are unchanged.

## Can picking the better reading get us above 95%?

No. Even with the correct answer available to make the choice for
each word, too many targets have **two incorrect answers**. This
ceiling applies to choosing between two whole readings with the
same segmentation. It does not bound new analyses or different splits.

| Screened development panel | Targets | CrispNLP | Stanza | Only CrispNLP correct | Only Stanza correct | Both wrong | Best possible choice | Additional correct needed above 95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Arabic PADT](ar_padt.padt_nocharlm.peer.tsv) | 27,329 | 85.55% | 87.96% | 920 | 1,578 | 2,371 | 91.32% | 1,005 |
| [Hebrew Knesset](he.iahltwiki_nocharlm.peer.tsv) | 5,061 | 82.57% | 77.55% | 459 | 205 | 677 | 86.62% | 424 |
| [Hebrew Wiki](wiki.iahltwiki_nocharlm.peer.tsv) | 8,350 | 80.69% | 83.43% | 338 | 566 | 1,046 | 87.47% | 629 |

The counts come from `all_joint` before the optional Arabic case pass.
Each word needs a correct POS tag, explicit lemma and exact feature
bundle, including an unmarked bundle. The ceiling is one minus the
fraction in `neither`. The last column subtracts the number correct
under that ceiling from `needed_above_95`.

## Where Stanza helps

On PADT, Stanza gets 283 more UPOS tags right (95.18% versus 94.15%)
and 939 more case values right (94.27% versus 88.04%). It loses
134 complete readings tagged X. The same Hebrew Wiki peer gains 54
complete verbs on Wiki and loses 58 on Knesset.

Two simulations change one field when the other two fields agree.
In those rows `peer` is the resulting hybrid. The native output stays
unchanged. The values below are net changes in complete readings.

| Change | Arabic PADT | Hebrew Knesset | Hebrew Wiki |
| --- | ---: | ---: | ---: |
| Take peer features on matching UPOS and lemma | +628 | −199 | +87 |
| Take peer lemma on matching UPOS and features | −142 | −8 | −18 |

Agreement does not establish accuracy. The `agreed_joint_predictions`
row counts complete, identical predictions without looking at gold
boundaries or labels. It excludes punctuation and symbols. Wrong
splits can create multiple incorrect agreements. The denominator
therefore counts predictions, unlike the reference word denominator
in `all_joint`. The last column below divides correct agreements by
all eligible reference words.

| Panel | Correct agreements / agreed predictions | Precision | Reference words recovered |
| --- | ---: | ---: | ---: |
| Arabic PADT | 22,460 / 23,845 | 94.19% | 82.18% |
| Hebrew Knesset | 3,720 / 4,094 | 90.86% | 73.50% |
| Hebrew Wiki | 6,400 / 7,071 | 90.51% | 76.65% |

A disagreement list can help prioritize manual review. Include a
sample of agreements and inspect printed boundaries separately.

## Exposure checks

The [screening hashes](screen.sha256) cover normalized whole-passage
comparisons with [UD 2.17 Arabic PADT](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/r2.17),
[Hebrew Wiki](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTwiki/tree/r2.17)
and [Hebrew Knesset](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTKnesset/tree/r2.17)
training inputs. These public files are proxies for possible Stanza
exposure. The exact training history of the models is unknown.

- PADT matches four of 909 development passages, leaving 905 and
  removing ten eligible words. In the other direction, the [native
  fit](../padt/README.md) excludes three training passages.
- The Wiki training file matches none of 268 Knesset or 348 Wiki
  passages. Both screened Hebrew comparisons use the Wiki peer.
- The Knesset training file matches 258 of 268 Knesset passages and
  none of the Wiki passages. Keep the [unscreened comparisons](full/)
  separate. The high Knesset-on-Knesset result is unsuitable for
  deciding whether to adopt a peer.

The [reference hashes](peer.sha256) identify the model inputs, exports,
predictions and private review files. No peer predictions or parameters
enter training or public archives. These development panels informed
design decisions. Whole-passage checks miss partial reuse and changed
boundaries. Independent evaluation is still required.

## Arabic case correction

The [optional native pass](../../TRAINING.md#arabic-case-correction)
uses only PADT training annotations. It can replace an existing case
value while retaining the other predicted attributes. No Stanza
scores, labels or weights are inputs to this model.

| Complete reading policy on all 27,339 eligible words | Correct | Corrected | Lost | Net |
| --- | ---: | ---: | ---: | ---: |
| [Frozen native readings](../words/ar_padt.full.words.tsv) | 23,390 | — | — | — |
| [Revise all marked cases](initial/ar_padt.full.case.tsv) | 23,555 | 436 | 271 | +165 |
| [Preserve numerals](ar_padt.full.case.tsv) | 23,562 | 433 | 261 | +172 |
| [Also require both passes to agree](agreement/ar_padt.full.agree.tsv) | 23,538 | 346 | 198 | +148 |

The [first version](https://github.com/CrispStrobe/CrispNLP/tree/dcfee95)
lost seven net numeral readings. The [selected policy](https://github.com/CrispStrobe/CrispNLP/tree/e744707)
keeps the previous bundle on predicted NUM and maximizes complete
readings in this comparison. The agreement experiment adds
`guesses[j] != label` to that preservation condition in
[context.cpp](https://github.com/CrispStrobe/CrispNLP/blob/e744707/src/context.cpp).
It loses fewer existing readings and yields six more correct component
readings than the selected version, at the cost of 30 fewer correct
single words. All three use the [same fitted weights](case.sha256).

The selected policy raises case accuracy from 88.05% to 89.26%
(13,462 of 15,082) and complete readings from 85.56% to 86.18%.
It adds 164 correct readings on single words and eight inside
clitic ranges. The [screened comparison](ar_padt.screened.case.tsv)
also gains 172. Segmentation, UPOS and lemmas are unchanged.

On the [screened Stanza comparison after correction](ar_padt.case.peer.tsv),
CrispNLP is right on 915 words Stanza misses and wrong on 1,401
that Stanza gets right. Both miss 2,376. The best possible choice
between these whole readings is 91.31%, leaving 1,010 further
corrections needed to pass 95%. This is a development result.
