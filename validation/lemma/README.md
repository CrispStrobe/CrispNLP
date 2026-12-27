# Native lemma fallback, 27 December 2026

[Reproduce the training](../../TRAINING.md#native-lemma-fallback) · [SHA-256 digests](SHA256SUMS) · [Earlier Stanza experiment](../accuracy/README.md)

The [C++ model](https://github.com/CrispStrobe/CrispNLP/tree/9cf78e4)
keeps the existing native and whole-form readings. It predicts unfamiliar
forms with a supervised lexicon, optional inflection lookup and a ranker
trained on affix edits. The Stanza comparison inspired the decision to
reserve fallback for uncertain readings. These fits use source annotations.
They contain no Stanza predictions, weights or evaluation-derived word lists.

## Development results

The metric is the exact lemma returned by the API on reconstructed text.
An abstention or boundary miss is an error. Copying is an explicit learned
choice. See the `copy` and `lemma_with_identity` rows for its effect.
The first table always uses the same split morphology and GGUF as the
[earlier native pipeline](../accuracy/README.md). The Greek dictionary
is supplied only at inference. The other new inputs are training data.

| Evaluation and change | Correct | Accuracy | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: |
| Greek MACULA, prior | 18,782 / 20,244 | 92.78% | | |
| [Same training data, native ranker](grc.rank.metrics.tsv) | 19,249 / 20,244 | 95.08% | 519 | 52 |
| [Ranker with CrispFolio](grc.pack.metrics.tsv) | 19,704 / 20,244 | **97.33%** | 960 | 38 |
| Hebrew Knesset, prior | 2,135 / 2,439 | 87.54% | | |
| [Same training data, native ranker](he-fit.rank.metrics.tsv) | 2,262 / 2,439 | 92.74% | 153 | 26 |
| [Add Knesset training passages](he-plus.rank.metrics.tsv) | 2,293 / 2,439 | 94.01% | 176 | 18 |
| [Add Knesset and Wiki training passages](he-all.rank.metrics.tsv) | 2,326 / 2,439 | **95.37%** | 206 | 15 |
| Hebrew Wiki, prior | 2,863 / 3,597 | 79.59% | | |
| [Knesset and Wiki ranker on Wiki](he.wiki.metrics.tsv) | 3,284 / 3,597 | 91.30% | 473 | 52 |

Every fixed and lost count compares with the original split model for that
panel. All 17,929 Greek and 1,852 Knesset whole-form decisions stayed
unchanged. The remaining Greek words improved from 886 to 1,808 correct
out of 2,315. Hebrew improved from 296 to 487 out of 577 aligned fallback
words. Ten further Knesset words and 53 Wiki words failed alignment.

An additional [expanded Hebrew morphology fit](he.extended.metrics.tsv)
kept 2,326 correct Knesset lemmas and raised exact feature accuracy from
70.88% to 73.87%. It reached [3,316 / 3,597 on Wiki](he.wiki-extended.metrics.tsv)
(92.19%). For these two reports the prior column uses the expanded
morphology file alone. Compare against the original baseline above for
the combined change.

Joint POS, lemma and feature accuracy is 87.78% on Greek with CrispFolio,
71.77% on Knesset with expanded morphology and 65.61% on Wiki with expanded
morphology. These figures cover 17,265, 1,810 and 2,533 feature-bearing
words respectively. The model leaves syntax and entity decisions unchanged.

## Comparison with the offline reference

On the [screened Greek subset](grc.screened.metrics.tsv) used in the
Stanza experiment the native pipeline reached 16,777 / 17,250 (97.26%)
with CrispFolio. The offline fallback got 17,019. On Knesset the
corresponding counts are 2,326 and 2,331. Stanza had supplied token
boundaries. CrispNLP predicted them. Reference training exposure and
annotation conventions differ. To reproduce the Greek screen, generate
`inputs/grc-filtered-dev.conllu` using the [screening recipe](../accuracy/README.md#reproduce)
and run the following command.

```sh
build/crispnlp audit-lemma grc inputs/grc.gguf out/grc.split.morph out/grc-fit.lemma inputs/grc-filtered-dev.conllu inputs/grc.folio
```

## How stable is the result?

[Per-book and per-protocol counts](panels.metrics.tsv) reproduce both totals.
Run `scripts/lemma-panels.sh` after the training steps. Greek ranges from
96.80% to 97.51% across three books. Luke accounts for 16,672 targets.
Knesset ranges from 93.33% to 100% across eight protocols. Three score
below 95% and one protocol supplies 1,826 of the 2,439 targets.

Resampling whole units gives descriptive 95% percentile intervals of
96.80–97.51% for Greek and 94.95–97.40% for Knesset. For each panel with
n units, enumerate the n to the power n ordered draws of n whole units
with replacement. For each draw divide summed correct counts by summed
targets. Take the nearest ranks at 2.5% and 97.5%. There are 27 and
16,777,216 draws. Three books cannot establish accuracy across Greek genres.

These panels are for development. The Greek data covers Koine texts and
the Hebrew data covers modern Hebrew. The evaluation retains the
[original exclusions](../README.md) for missing annotations, multiword
components, punctuation and symbols. The additional training inputs
were screened against the development passages. This check cannot
identify all partial quotations or pretraining exposure. Independent
works, raw typography and clitic-level gold data remain necessary.
