# How often is the whole reading correct?

[Reproduce these runs](../../TRAINING.md#corpus-specific-models) · [Input pins](../../data/corpora.tsv) · [Model hashes](SHA256SUMS) · [Credits and terms](../../data/CORPORA.md)

All results are **development measurements**. Each row uses its own
annotation scheme. Combining them into one accuracy number would hide
differences in tasks, periods and denominators. No official UD test split
was used. The pinned GGUFs and other pre-existing inputs have their own
training histories. Filtering newly fitted layers cannot establish that
a passage was unseen by every component.

## Predicted boundaries and tags

| Panel | Word targets | UPOS | Explicit lemma | With features | Exact bundle | All three | Extra correct for >95% joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Latin LLCT](la_llct.pos.tsv) | 20,679 | 99.32% | 98.32% | 16,258 | 92.83% | 91.44% | 580 |
| [Persian Seraji](fa_seraji.pos.tsv) | 14,320 | 95.43% | 98.14% | 10,356 | 94.73% | 92.85% | 223 |
| [Persian PerDT](fa_perdt.pos.tsv) | 22,082 | 95.56% | 98.41% | 13,213 | 95.02% | 91.39% | 478 |
| [Arabic UniMorph forms](ar_ara.pos.tsv) | 12,835 | 81.08% | 75.75% | 12,835 | 61.57% | 53.00% | 5,391 |
| [Arabic QuranMorph projection](ar_qm.pos.tsv) | 6,194 | 95.74% | 93.99% | 1,628 | 93.49% | 85.26% | 159 |

The input is reconstructed text, one source sentence, verse or isolated
form per call. The analyzer predicts boundaries. Alignment requires the
same byte span and spelling. Four PerDT targets missed alignment and
remain errors. POS and explicit lemma use all eligible surface words.
No automatic identity credit is given on abstention. Feature accuracy and
joint correctness use **only** targets with annotated features. Joint
requires the correct tag, explicit lemma and entire feature string.
QuranMorph supplies only one projected verb feature per eligible verb.
These figures do not measure sentence splitting, multiword decomposition,
syntax or named entities.

## What changed at each stage?

| Panel | Starter lemmas | Split lemmas | With ranker or patterns | With corpus POS | Joint before → after POS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Latin LLCT | [320](la_llct.base.tsv) | 20,067 | [20,109](la_llct.tsv) | 20,331 | 11,410 → 14,866 |
| Persian Seraji | [127](fa_seraji.base.tsv) | 13,814 | [14,064](fa_seraji.tsv) | 14,054 | 8,357 → 9,616 |
| Persian PerDT | [269](fa_perdt.base.tsv) | 21,602 | [21,728](fa_perdt.tsv) | 21,732 | 11,544 → 12,075 |
| Arabic UniMorph | [21](ar_ara.base.tsv) | 0 | [7,477](ar_ara.tsv) | 9,723 | 1,063 → 6,803 |
| Arabic QuranMorph | [104](ar_qm.base.tsv) | 5,437 | [5,681](ar_qm.tsv) | 5,822 | 1,011 → 1,388 |

The first three columns keep the native POS prediction. The last stage
changes only the POS layer feeding the readings. Neither CrispFolio nor
an external tagger supplies answers here. Each paired TSV gives prior
and current counts, corrections, losses and misses on both sides.
Seraji gained 25 lemmas and lost 35 after retagging. For UniMorph,
retagging improved joint accuracy while losing 30 net exact bundles.

## Transfer across Persian treebanks

| Training → evaluation | UPOS | Lemma | Features | Joint |
| --- | ---: | ---: | ---: | ---: |
| [PerDT → Seraji](fa_perdt.on-fa_seraji.tsv) | 81.31% | 96.01% | 60.56% | 49.22% |
| [Seraji → PerDT](fa_seraji.on-fa_perdt.tsv) | 82.57% | 94.11% | 68.69% | 58.74% |

Changing treebanks changes genre and annotation conventions together.
Even when a headword transfers, its part of speech or exact feature
inventory often does not. Both transferred POS layers hurt joint accuracy
compared with the original GGUF tags on the same morphology models.
Choose a target annotation scheme before adapting or pooling either source.
LLCT also has a narrow genre. Its high POS score applies to legal charters.

## Arabic error analysis

For the isolated form task, letter-for-letter suffix edits cannot readily
recover unpointed headwords from fully vocalized words. With all members
of each development headword family held out, there were no exact lexical
hits. The successive trials retained the same 12,835 targets.

| Trial | Correct lemmas | Correct bundles | Correct joint |
| --- | ---: | ---: | ---: |
| [Literal affixes](ar_ara.literal.tsv) at [0b1cd45](https://github.com/CrispStrobe/CrispNLP/tree/0b1cd45) | 57 | 6,105 | 39 |
| [Unpointed affixes](ar_ara.plain.tsv) at [768dd6d](https://github.com/CrispStrobe/CrispNLP/tree/768dd6d) | 3,204 | 6,105 | 2,388 |
| [Vowel features](ar_ara.vowels.tsv) at [484541c](https://github.com/CrispStrobe/CrispNLP/tree/484541c) | 3,494 | 7,903 | 2,868 |
| [Internal letter edits](ar_ara.pos.tsv) at [47b7e27](https://github.com/CrispStrobe/CrispNLP/tree/47b7e27) | 9,723 | 7,903 | 6,803 |

Use the same train and audit commands at each revision. Omit
`--unpointed` for the first trial. The final model still struggles with
unseen paradigms. Some identical inputs have multiple target bundles.
Individual inflection rows receive equal weight, including syncretic forms.
The QuranMorph experiment uses a distinct training set, period, input
orthography and much narrower feature projection. Its scores cannot
substitute for a Modern Standard Arabic prose evaluation.

## Does replacing POS help Greek and Hebrew?

These ablations change the POS layer on the [existing panels](../lemma/README.md).
The baseline keeps the same lemma, feature and dictionary files. Each cell
shows original GGUF tags → optional corpus tags.

| Panel and fit | UPOS | Explicit lemma | Exact bundle | Joint |
| --- | ---: | ---: | ---: | ---: |
| [Greek](grc-fit.pos.tsv) | 97.04 → 97.93% | 95.08 → 94.90% | 91.04 → 90.85% | 86.34 → 86.81% |
| [Greek with CrispFolio](grc-fit.pack.pos.tsv) | 97.04 → 97.93% | 97.33 → 97.25% | 91.04 → 90.85% | 87.78 → 88.22% |
| [Knesset subset fit](he-fit.pos.tsv) | 90.28 → 85.98% | 92.74 → 91.43% | 70.88 → 67.68% | 67.68 → 64.64% |
| [Knesset expanded fit](he-all.he.pos.tsv) | 90.28 → 91.18% | 95.37 → 95.53% | 73.87 → 73.54% | 71.77 → 71.49% |
| [Wiki expanded fit](he-all.wiki.pos.tsv) | 79.82 → 86.85% | 92.19 → 92.16% | 71.69 → 75.76% | 65.61 → 71.85% |

The small Knesset model regressed on every metric. It is reproducible
from source and excluded from the downloadable layers. The expanded
Hebrew tagger recovers 158 net joint Wiki readings but loses five on
Knesset. On Greek with CrispFolio it costs 17 net lemmas to gain 76
joint readings. Keep the original POS if optimizing those Greek lemmas.
All layers remain opt-in. [POS hashes](pos.sha256) include the failed fit.
