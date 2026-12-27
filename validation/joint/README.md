# Joint POS, lemma and morphology

[Training recipe](../../TRAINING.md#joint-readings) · [Code](../../src/joint.cpp) · [Input and model hashes](SHA256SUMS)

**No panel clears 95% for the complete reading.** On Latin charters,
15,452 of 16,258 feature bundles match exactly, six above the count needed
for a strict 95% pass. Only 15,225 also have the right POS and explicit
lemma. The two Persian fits also exceed 95% on features in their own
treebanks. Swapping sources sharply reduces accuracy.

These are development results. We inspected them when choosing modes.
The panels contain reconstructed sentences or verses. Boundaries are
predicted. Unaligned targets and missing answers count as errors.
UPOS and explicit lemma use all eligible surface words. Exact features
and joint accuracy use only words with annotated features. Multiword
components are outside this evaluation. Each TSV also includes
`joint_including_unmarked`, which accepts an empty bundle for `_`.
See the [acceptance criteria](../../PLAN.md#acceptance-criteria) for
independent testing.

## Changing a reading only when POS or lemma changes

All rows here use `--joint-retag`. The gain and loss columns count
previous errors corrected and previously correct readings lost. The
gap is the net additional correct readings needed to exceed 95%.

| Panel | Targets | Prior joint | Corrected | Lost | Joint | Gap | UPOS | Lemma | Features |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Latin LLCT](la_llct.retag.tsv) | 16,258 | 93.52% | 24 | 4 | 93.65% | 221 | 99.43% | 98.54% | 95.04% |
| [Koine Greek](grc.retag.tsv) | 17,265 | 88.49% | 52 | 3 | 88.77% | 1,075 | 98.27% | 97.25% | 91.12% |
| [Hebrew Knesset](he.retag.tsv) | 1,810 | 71.93% | 39 | 23 | 72.82% | 402 | 92.66% | 95.49% | 74.86% |
| [Hebrew Wiki](he.retag.on-wiki.tsv) | 2,533 | 72.40% | 60 | 29 | 73.63% | 542 | 88.07% | 92.30% | 77.73% |
| [Persian Seraji](fa_seraji.retag.tsv) | 10,356 | 92.85% | 136 | 73 | 93.46% | 160 | 95.92% | 98.20% | 95.23% |
| [Persian PerDT](fa_perdt.retag.tsv) | 13,213 | 91.39% | 201 | 131 | 91.92% | 408 | 95.92% | 98.53% | 95.22% |
| [Arabic QuranMorph](ar_qm.retag.tsv) | 1,628 | 85.26% | 15 | 8 | 85.69% | 152 | 95.88% | 94.22% | 93.67% |
| [Seraji → PerDT](fa_seraji.retag.on-fa_perdt.tsv) | 13,213 | 58.74% | 62 | 40 | 58.90% | 4,770 | 82.84% | 94.12% | 68.81% |
| [PerDT → Seraji](fa_perdt.retag.on-fa_seraji.tsv) | 10,356 | 49.22% | 114 | 148 | 48.89% | 4,776 | 81.28% | 96.10% | 60.72% |

## Comparing all three options

Each cell gives the number of complete readings correct on the same
targets as above. Full replacement uses the selected triple even when
only its features differ. Suffix mode also proposes novel readings.
The last three columns count remaining errors in retag mode, assigning
each to the first failed check.

| Panel | Prior | Retag | Full | Suffix | Boundary or POS | Further lemma | Further features |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Latin LLCT | 15,205 | [15,225](la_llct.retag.tsv) | [15,098](la_llct.tsv) | [15,081](la_llct.suffix.tsv) | 107 | 250 | 676 |
| Koine Greek | 15,278 | [15,327](grc.retag.tsv) | [15,311](grc.tsv) | [14,756](grc.suffix.tsv) | 320 | 446 | 1,172 |
| Hebrew Knesset | 1,302 | [1,318](he.retag.tsv) | [1,306](he.tsv) | [1,280](he.suffix.tsv) | 133 | 53 | 306 |
| Hebrew Wiki | 1,834 | [1,865](he.retag.on-wiki.tsv) | [1,875](he.on-wiki.tsv) | [1,803](he.suffix.on-wiki.tsv) | 279 | 69 | 320 |
| Persian Seraji | 9,616 | [9,679](fa_seraji.retag.tsv) | [9,691](fa_seraji.tsv) | [9,660](fa_seraji.suffix.tsv) | 454 | 167 | 56 |
| Persian PerDT | 12,075 | [12,145](fa_perdt.retag.tsv) | [12,110](fa_perdt.tsv) | [12,075](fa_perdt.suffix.tsv) | 568 | 195 | 305 |
| Arabic QuranMorph | 1,388 | [1,395](ar_qm.retag.tsv) | [1,403](ar_qm.tsv) | [1,222](ar_qm.suffix.tsv) | 49 | 150 | 34 |
| Seraji → PerDT | 7,761 | [7,783](fa_seraji.retag.on-fa_perdt.tsv) | [7,798](fa_seraji.on-fa_perdt.tsv) | [7,726](fa_seraji.suffix.on-fa_perdt.tsv) | 1,962 | 867 | 2,601 |
| PerDT → Seraji | 5,097 | [5,063](fa_perdt.retag.on-fa_seraji.tsv) | [5,059](fa_perdt.on-fa_seraji.tsv) | [4,980](fa_perdt.suffix.on-fa_seraji.tsv) | 2,035 | 387 | 2,871 |

Use retag mode for Latin, Greek, Hebrew Knesset and PerDT. Full replacement
did better on Seraji (93.58%) and Wiki (74.02%). This choice depends on
the target source. For each arrow above, every fitted layer comes from
the source on the left. The other treebank supplies evaluation text only.
Divergent annotation policies and domains both matter. The experiment
cannot separate their effects.

## Controls and failures

- Latin wide, Greek agreement with CrispFolio and Hebrew surface use the
  [context baselines](../context/README.md). Persian and Arabic use the
  [POS baselines](../corpora/README.md) with split morphology and lemma.
  The paired analyzer changes only the joint layer. Arabic uses a limited
  projection with marked verb features. The prior has 1,388 complete
  readings. The separate agreement experiment had 1,395. Full replacement
  reaches 1,403 (86.18%). Only aggregate scores are included for this source.
- In the full mode TSVs, `path_single` has one known reading and
  `path_ambiguous` has competing readings. `path_fallback` includes
  unknown and protected words. On Greek this group contains 2,418
  targets with 1,168 errors. The model gained 140 readings on single
  candidates and lost 107 on ambiguous ones. The full Latin model lost
  104 on ambiguous words alone. Retag mode groups all retained readings
  under `path_unchanged`. Unaligned targets have their own row.
- The suffix experiment lost 522 Greek and 166 Arabic readings relative
  to the prior. It stays off by default. The [offline Stanza
  comparison](../accuracy/README.md#where-stanza-helps) suggests
  reviewing fallback lemmas with a second analyzer. Its scores cover
  different inputs and earlier models. No peer annotations entered
  this experiment.
