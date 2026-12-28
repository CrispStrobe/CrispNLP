# Morphology from the predicted lemma

[Reproduce](../../TRAINING.md#morphology-from-the-predicted-lemma) · [Model digests](SHA256SUMS) · [Earlier joint results](../joint/README.md)

On Koine Greek, the new model gains **286 complete readings** when
applied to all eligible words. It gains 166 on unseen spellings and
120 on known spellings. On modern Hebrew, applying it only to unseen
spellings gives the better joint score on both panels.

## Same texts and earlier predictions

The primary score requires the exact predicted span, POS, explicit
lemma and entire feature bundle on words with annotated features.
Abstentions and missed boundaries remain in the denominator. The table
compares the same analyzer with the optional feature model off and on.
Corrections and losses are relative to the prior in that row.

| Panel | Scope | Targets | Prior joint | Corrected | Lost | New joint | Exact features |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Koine Greek | [Unseen](grc.tsv) | 17,265 | 88.77% | 210 | 44 | 89.74% | 91.90% |
| Koine Greek | [All eligible](grc.all.tsv) | 17,265 | 88.77% | 451 | 165 | **90.43%** | 92.60% |
| Hebrew Knesset | [Unseen](he.tsv) | 1,810 | 72.82% | 11 | 7 | **73.04%** | 74.70% |
| Hebrew Knesset | [All eligible](he.all.tsv) | 1,810 | 72.82% | 50 | 55 | 72.54% | 74.25% |
| Hebrew Wiki | [Unseen](he.wiki.tsv) | 2,533 | 74.02% | 20 | 9 | **74.46%** | 78.01% |
| Hebrew Wiki | [All eligible](he.wiki.all.tsv) | 2,533 | 74.02% | 80 | 79 | 74.06% | 77.69% |

Greek uses the agreement model, the separate CrispFolio pack and
joint retagging. Knesset uses expanded Hebrew training data, context
and joint retagging. Wiki uses the same Hebrew files and full joint
replacement. The [script](../../scripts/paradigm.sh) checks the
prior counts and rejects POS or lemma changes. Comparisons between
languages have different annotation schemes and coverage.

## Where the change helps

- On the 2,418 eligible unseen Greek targets, correct complete readings
  rise from 1,250 to 1,416 (51.70% to 58.56%). Across all 5,030 marked
  Greek verbs, the count rises from 4,128 to 4,309. Correct tense values
  rise from 4,627 to 4,751 on 5,031 words with that attribute.
- Correct unseen Hebrew readings increase from 71 to 75 on 220 Knesset
  targets and from 246 to 257 on 504 Wiki targets. The Knesset joint
  gain comes with **three fewer exact feature bundles** (1,355 to
  1,352). A feature correction can leave a wrong POS or lemma in place.
  The small gains need confirmation on independent material.
- The model records exact training spellings across all eligible POS
  tags. Each `path_*` row counts one disjoint group of marked targets.
  Seen and unseen refer to the spelling, including case and diacritics.
  Retained words keep their earlier analysis. Unaligned words are a
  separate group. The `joint_including_unmarked` metric also counts
  rows where the reference supplied no features.

## Remaining errors

Each target is assigned to its first failing stage. The ceiling assumes
perfect features on every word where both POS and lemma already match.
The last column counts extra complete readings needed for a strict
development score above 95%.

| Panel and scope | Boundary or POS | Further lemma | Further features | Ceiling | Extra correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greek, all eligible | 320 | 446 | 886 | 95.56% | 789 |
| Knesset, unseen | 133 | 53 | 302 | 89.72% | 398 |
| Wiki, unseen | 279 | 69 | 299 | 86.26% | 521 |

These development panels informed the choice of scope. Inputs are
reconstructed texts and exclude multiword components from scoring.
No new blind data or external teacher predictions were used. The
[independent evaluation requirements](../../PLAN.md#acceptance-criteria)
still apply before claiming 95% correctness.
