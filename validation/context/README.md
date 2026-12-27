# What can better morphology fix?

[Reproduction](../../TRAINING.md#contextual-morphology) · [Earlier pipeline](../corpora/README.md) · [Layer hashes](SHA256SUMS) · [Source terms](../../data/CORPORA.md)

On Latin charters, wider context raises complete readings from 91.44%
to 93.52%. Correct case labels rise by 343. For Persian, even a perfect
feature predictor on top of the frozen tags and lemmas would stay below
95% joint correctness on both development panels. POS errors dominate
those panels.

These are **development comparisons**, including choices made after
inspecting the scores. They are unsuitable as final quality estimates.
The fixed input is one reconstructed source sentence or verse at a time.
The GGUF, POS layer, split morphology, lemma file and optional Greek
CrispFolio pack stay the same within each pair. The analyzer predicts
boundaries. Wrong spans and abstentions count as errors. No new test
corpus, Stanza answers or external inference service is involved.

## Where the errors are

The primary score requires POS, explicit lemma and the entire feature
bundle to agree on a word with annotated features. Each error is counted
once, at the earliest failing stage. The first column of errors includes
missed boundaries. The ceiling assumes perfect bundles on all words with
both POS and lemma already correct. It is specific to the current pipeline.

| Panel and context mode | Targets | Boundary or POS errors | Further lemma errors | Further bundle errors | Joint | Ceiling | Extra correct for >95% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Latin LLCT, wide](la_llct.wide.tsv) | 16,258 | 127 | 250 | 676 | 93.52% | 97.68% | 241 |
| [Greek, agreement](grc.agree.tsv) | 17,265 | 376 | 447 | 1,164 | 88.49% | 95.23% | 1,124 |
| [Hebrew Knesset, surface](he.tsv) | 1,810 | 148 | 53 | 307 | 71.93% | 88.90% | 418 |
| [Hebrew Wiki, surface](he.wiki.tsv) | 2,533 | 305 | 73 | 321 | 72.40% | 85.08% | 573 |
| [Persian Seraji, surface](fa_seraji.tsv) | 10,356 | 510 | 173 | 60 | 92.83% | 93.40% | 226 |
| [Persian PerDT, surface](fa_perdt.tsv) | 13,213 | 609 | 214 | 309 | 91.43% | 93.77% | 472 |
| [Arabic QuranMorph, agreement](ar_qm.agree.tsv) | 1,628 | 52 | 154 | 27 | 85.69% | 87.35% | 152 |

Subtract successive counts from the target total using `upos_on_marked`,
`upos_lemma_on_marked` and `joint`. Each TSV also reports joint accuracy
by reference POS. The `recall_*` rows count exact attribute values on
words with that reference attribute. Several attributes may fail on one
word. Extra attributes invalidate the exact bundle. `unmarked` measures
agreement with an empty feature column. `joint_including_unmarked`
includes these rows and treats an empty prediction like an underscore.
An underscore may mean missing annotation. The primary metric keeps its
original denominator.

## Comparison of all fits

Each cell links to an audit and shows the number of jointly correct
readings. All figures on a row have the same denominator above.
The final column removes lexical constraints from the agreement model.
The wide trial covered Latin, Greek and Hebrew. Dashes mark untested fits.

| Panel | Original | Surface | Agreement | Wide | Compact | Unrestricted agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Latin LLCT | 14,866 | [15,059](la_llct.tsv) | [15,152](la_llct.agree.tsv) | [15,205](la_llct.wide.tsv) | [15,170](la_llct.compact.tsv) | [15,154](la_llct.free.tsv) |
| Greek | 15,232 | [15,257](grc.tsv) | [15,278](grc.agree.tsv) | [15,272](grc.wide.tsv) | [15,239](grc.compact.tsv) | [15,204](grc.free.tsv) |
| Knesset | 1,294 | [1,302](he.tsv) | [1,281](he.agree.tsv) | [1,292](he.wide.tsv) | [1,290](he.compact.tsv) | [1,275](he.free.tsv) |
| Wiki | 1,820 | [1,834](he.wiki.tsv) | [1,836](he.agree.wiki.tsv) | [1,831](he.wide.wiki.tsv) | [1,829](he.compact.wiki.tsv) | [1,799](he.free.wiki.tsv) |
| Seraji | 9,616 | [9,613](fa_seraji.tsv) | [9,603](fa_seraji.agree.tsv) | — | [9,596](fa_seraji.compact.tsv) | [9,581](fa_seraji.free.tsv) |
| PerDT | 12,075 | [12,081](fa_perdt.tsv) | [12,074](fa_perdt.agree.tsv) | — | [12,064](fa_perdt.compact.tsv) | [12,070](fa_perdt.free.tsv) |
| QuranMorph | 1,388 | [1,391](ar_qm.tsv) | [1,395](ar_qm.agree.tsv) | — | [1,388](ar_qm.compact.tsv) | [1,390](ar_qm.free.tsv) |

The unrestricted trials used [the agreement implementation](https://github.com/CrispStrobe/CrispNLP/tree/6c2ff07)
with the learned `L` rows removed from a copy of each file before audit.
The short reports predate the per-tag breakdown. Reproduce the comparison
by running `grep -v '^L' model.agree.ctx > model.free.ctx` and passing
that copy to the same `audit-context` command. The primary counts are
comparable. Hosted checks repeat all named training modes in the table
for the distributable sources. The unrestricted trials and QuranMorph
remain separate research results.

## What to use

- **Latin.** The wide model corrects 502 joint readings and loses 163.
  It gets 15,443 of 16,258 feature bundles right (94.99%). Strictly
  exceeding 95% takes 15,446. It reduces joint errors on nouns by 154
  and determiners by 115. Proper names still account for 320 joint
  misses. Removing singleton features shrinks 43,167,626 bytes to
  30,883,772 and costs 35 correct joint readings. The archive includes
  the wide fit. This is a narrow historical legal genre.
- **Greek.** Agreement corrects 483 readings and loses 437. Verb joint
  accuracy loses 102 net readings. Tense recall drops by 92 values.
  Prefer the earlier model for verbs until this regression is understood.
  The wide model is larger and six joint readings behind agreement.
- **Hebrew.** The surface model adds eight correct Knesset and fourteen
  Wiki readings. Agreement gains another two on Wiki but loses 21 on
  Knesset relative to surface. The shared archive includes the surface
  model. Small differences need independent validation.
- **Persian.** The surface model loses three complete Seraji readings
  and gains six on PerDT. Neither agreement nor compact improves on the
  original joint counts. Retain the earlier split files. The context
  models are reproducible but omitted from downloads.
- **Arabic.** Agreement gains seven complete readings on the local
  QuranMorph projection. Only verbs have a projected feature label.
  This result says little about full Arabic morphology. No QuranMorph
  files or fitted layers are uploaded. The isolated UniMorph paradigm
  experiment has no surrounding words to model.
