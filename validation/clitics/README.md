# Arabic and Hebrew clitic readings

[Training and evaluation](../../TRAINING.md#arabic-and-hebrew-clitics) · [CLI and C++](../../README.md#expand-arabic-and-hebrew-clitics) · [Arabic source terms](../../data/CORPORA.md#arabic-news-research) · [Hebrew source terms](../../data/HEBREW-WIKI.md)

The input is reconstructed surface text. The analyzer predicts boundaries
and decides which printed tokens to expand. It can restore letters in
the component forms. It keeps all original offsets on the printed token.
The decoder receives no gold boundaries, component forms, lemmas, POS,
features or dependency annotations at inference.

## Exact expansions

A true positive needs the same printed byte span and **every component
form in the right order**. An incorrect expansion counts as both a false
positive and a missed reference range. A correctly retained single word
does not count as a split. The last two columns measure complete word
readings.

| Development panel | Gold splits | Predicted | Exact | Precision | Recall | F1 | Component joint | All words joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Arabic PADT](ar_padt.clitics.tsv) | 4,010 | 3,999 | 3,805 | 95.15% | 94.89% | 95.02% | 85.24% | 81.52% |
| [Hebrew Knesset](he.clitics.tsv) | 1,268 | 1,261 | 1,207 | 95.72% | 95.19% | 95.45% | 84.97% | 81.37% |
| [Hebrew Wiki](wiki.clitics.tsv) | 2,281 | 2,269 | 2,167 | 95.50% | 95.00% | 95.25% | 82.87% | 79.90% |

The three development F1 scores are above 95% by point estimate.
On Arabic, one fewer exact split at the same prediction count
would put F1 below 95%. None of these panels is a blind test. The
experiments used development results to choose the model, and prior
GGUF exposure cannot be ruled out. The [acceptance criteria](../../PLAN.md#acceptance-criteria)
still require independent documents and confidence bounds.

## How much does predicting the split help?

All three runs in each TSV use the same frozen word decoder. The
`intact` column leaves tokens whole. The `lookup` column uses the
most frequent expansion of the exact printed spelling, retaining new
spellings. The `context` column ranks candidates and can generalize to
unseen spellings. A split error costs every component in its range.
A false split also costs a reference single word. The scorer excludes
punctuation, symbols, and words without a POS or explicit lemma.
The Hebrew panels each have five such components. All 8,263 PADT
components are eligible.

| Panel | Lookup split F1 | Correct splits on unseen spellings | Component readings with lookup | With context | Added correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arabic PADT | 80.97% | 1,043 / 1,211 | 5,284 | 7,043 / 8,263 | 1,759 |
| Hebrew Knesset | 84.48% | 259 / 299 | 1,748 | 2,228 / 2,622 | 480 |
| Hebrew Wiki | 77.71% | 695 / 775 | 2,727 | 3,939 / 4,753 | 1,212 |

A complete reading requires the correct form sequence, POS, explicit
lemma and whole feature bundle. The joint columns include words with
an unmarked bundle (`_`). The `marked_joint` rows restrict the denominator
to words with annotated features. `component` covers only words inside
reference ranges, `single` covers the rest, and `all` combines both.

| Panel | All eligible words correct with lookup | With context | With context, marked only |
| --- | ---: | ---: | ---: |
| Arabic PADT | 20,450 | 22,286 / 27,339 | 18,420 / 23,039 |
| Hebrew Knesset | 3,636 | 4,118 / 5,061 | 2,795 / 3,573 |
| Hebrew Wiki | 5,456 | 6,672 / 8,350 | 4,529 / 5,751 |

These word scores use a separately trained decoder. The previous
[Arabic](../padt/README.md) and [Hebrew](../paradigm/README.md)
surface experiments exclude all multiword components. Enabling the
new output preserves those surface readings.

## Remaining errors

On Arabic, 81 correct splits were missing from the candidate lists
and 124 were available but lost during ranking. On Knesset, 15 ranges
missed alignment, 8 more lacked the correct candidate and 38 lost
during ranking. The corresponding Wiki counts are 16, 27 and 71.
The `available` rows use the reference sequence only after inference
to check whether it was an option.

Counting the first failed condition for each eligible component gives
the following error breakdown.

| Panel | Boundary or expansion | POS | Lemma | Features |
| --- | ---: | ---: | ---: | ---: |
| Arabic PADT | 449 | 244 | 87 | 440 |
| Hebrew Knesset | 128 | 89 | 22 | 155 |
| Hebrew Wiki | 254 | 209 | 46 | 305 |

## Fitting experiments

The [initial run](initial/) at [a7f8343](https://github.com/CrispStrobe/CrispNLP/tree/a7f8343)
reached exact split F1 of 94.55%, 95.28% and 94.73% in table order.
[Stem and article evidence](stems/) at [f91d7a2](https://github.com/CrispStrobe/CrispNLP/tree/f91d7a2)
raised these to 94.99%, 95.37% and 95.12% but lost three, six and
four complete component readings respectively.

The [final run](https://github.com/CrispStrobe/CrispNLP/tree/6eeaf45)
allows templates with two occurrences and tells the word decoder
which adjacent words share a printed token. Relative to the stem run, this adds 24 correct component readings
on Arabic and two on each Hebrew panel. It loses
44 Arabic single-word readings, for a net loss of 20 across all
eligible Arabic words. The two changes were tested together, so this
comparison cannot attribute individual reading gains to either change.
Use the [Arabic digest](ar.clitics.sha256) and [Hebrew digest](he.clitics.sha256)
to check a refit. The Hebrew model is in the separate Wiki archive.
Only the research recipe and aggregate counts are available for PADT.
