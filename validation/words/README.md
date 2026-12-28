# Reading Arabic and Hebrew words after segmentation

The [clitic decoder](../clitics/README.md) chooses the word sequence
from printed text. The optional [word model](../../TRAINING.md#word-readings)
then predicts POS, lemma and morphology. The audit checks **every**
printed token span and component form against the frozen decoder.
All reported differences come after segmentation.

Use these results for development. The three panels informed model
selection. They do not measure performance on independent authors or
genres. Previous GGUF exposure cannot be ruled out. See the [criteria
for a claim above 95%](../../PLAN.md#acceptance-criteria).

## Scoring

The scorer reconstructs each passage from CoNLL-U printed forms and
spacing. For each eligible word it first checks the parent span and
the entire ordered expansion. A mistake costs every eligible word in
that range. Gold POS, lemmas, components and dependencies are withheld
from inference. Words without an explicit lemma or POS, punctuation
and symbols are excluded.

- `all_joint` requires UPOS, explicit lemma and the entire feature
  bundle, including an unmarked bundle (`_`). `marked_joint` restricts
  the denominator to words with annotated features.
- `single` covers intact reference words. `component` covers the words
  inside reference ranges. The `joint_VERB` and similar rows group
  complete readings by reference POS.
- `case` checks the value of the Case attribute on words annotated
  for case. It does not require the other attributes, POS or lemma.
- `prior` is the frozen decoder. `crisp` counts correct words in the
  indicated mode. `corrected` and `lost` compare the same items with
  the prior. `needed_above_95` counts total correct items required
  for a point estimate strictly above 95%.

## Complete readings

| Development panel | Prior | Backoff | Full | Corrected | Lost | Net | Still needed for >95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic PADT | 22,286 / 27,339 (81.52%) | [83.51%](ar_padt.backoff.words.tsv) | [85.56%](ar_padt.full.words.tsv) | 1,469 | 365 | +1,104 | 2,583 |
| Hebrew Knesset | 4,118 / 5,061 (81.37%) | [82.06%](he.backoff.words.tsv) | [82.57%](he.full.words.tsv) | 141 | 80 | +61 | 629 |
| Hebrew Wiki | 6,672 / 8,350 (79.90%) | [80.22%](wiki.backoff.words.tsv) | [80.69%](wiki.full.words.tsv) | 210 | 144 | +66 | 1,195 |

Backoff preserves dictionary bundles. Full mode also reconsiders
bundles for known words. The change counts compare full mode to the
prior. Both modes use the same predicted POS tags and lemmas.

| Panel | Single words | Components | POS | Lemma | Exact features |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arabic PADT | 16,182 / 19,076 (84.83%) | 7,208 / 8,263 (87.23%) | 25,739 / 27,339 (94.15%) | 25,200 / 27,339 (92.18%) | 23,824 / 27,339 (87.14%) |
| Hebrew Knesset | 1,925 / 2,439 (78.93%) | 2,254 / 2,622 (85.96%) | 4,645 / 5,061 (91.78%) | 4,767 / 5,061 (94.19%) | 4,243 / 5,061 (83.84%) |
| Hebrew Wiki | 2,770 / 3,597 (77.01%) | 3,968 / 4,753 (83.48%) | 7,481 / 8,350 (89.59%) | 7,708 / 8,350 (92.31%) | 6,943 / 8,350 (83.15%) |

## Remaining errors

Each miss appears once, under the first condition that failed in full mode.

| Panel | Parent span or expansion | POS | Lemma | Features |
| --- | ---: | ---: | ---: | ---: |
| Arabic PADT | 565 | 1,035 | 764 | 1,585 |
| Hebrew Knesset | 170 | 246 | 64 | 402 |
| Hebrew Wiki | 367 | 502 | 106 | 637 |

Arabic case accuracy rose from 12,036 to 13,279 of 15,082 words
(79.80% to 88.05%). This includes 139 more correct cases inside
ranges and 1,104 on single words. Both Hebrew panels gained a few
cases on components but lost the same number on single words.
Knesset held at 180 of 203 and Wiki at 364 of 395.

Full mode corrects more complete readings on all three panels.
Backoff limits the damage to previously correct items, losing 80
Arabic, seven Knesset and 27 Wiki readings. On Wiki, backoff also
retains seven more correct verb readings than full mode.

## Choosing how to handle unfamiliar words

The same fitted word model and clitic decoder were used throughout.
The following comparisons count all complete readings in full mode.

| Policy | Arabic PADT | Hebrew Knesset | Hebrew Wiki |
| --- | ---: | ---: | ---: |
| [Initial](initial/) | 23,386 | 4,169 | 6,712 |
| [Copy Arabic X, protect Hebrew names](alternatives/) | 23,378 | 4,174 | 6,732 |
| [Broader preservation](alternatives/) | 22,883 | 4,180 | 6,737 |

The [initial run](https://github.com/CrispStrobe/CrispNLP/tree/a5b3758)
replaced suffix guesses on unfamiliar forms and reconsidered all
dictionary bundles. It lost 108 net Arabic X readings and 26 net
Hebrew Wiki proper names relative to the clitic decoder.

The [second run](https://github.com/CrispStrobe/CrispNLP/tree/503a2cd)
used the form as lemma with no features when the replacement tag
was X in Arabic. In Hebrew it kept dictionary name bundles and
preserved suffix predictions for proper names unless the word tagger
predicted a verb. This brought Wiki names back to 348 correct.

The `variant` files in the same folder change only the two fallback
conditions in [WordModel::apply](https://github.com/CrispStrobe/CrispNLP/blob/503a2cd/src/words.cpp).
For Arabic, copy the form when the suffix tag is X and the replacement
tag is not VERB. For Hebrew, preserve any suffix prediction unless
the replacement tag is VERB. This cost 503 Arabic readings relative to
the initial run. Hebrew Wiki gained five complete readings over the
second run but lost seven proper names.

The [selected policy](https://github.com/CrispStrobe/CrispNLP/tree/c3a413c)
retains Arabic suffix readings tagged X when the word tagger or native
tag agrees. It keeps Hebrew suffix readings unless the word tagger
predicts a verb or newly identifies a proper name. This gives 23,390,
4,179 and 6,738 correct readings. Relative to broader preservation
Hebrew gains one Wiki reading and loses one Knesset reading. It
preserves the prior count of 348 Wiki names, with nine corrections
and nine losses. Arabic still loses 80 X readings relative to the
clitic decoder. It has 43 fewer correct case predictions than the
initial experiment despite a net gain of four complete readings.

The fitted weights have identical [Arabic](ar.words.sha256) and
[Hebrew](he.words.sha256) digests across runs. Reproduce the selected
policy with the [training recipe](../../TRAINING.md#word-readings).
The Hebrew file ships under [the Wiki terms](../../data/HEBREW-WIKI.md).
PADT data and models are excluded from public artifacts.
