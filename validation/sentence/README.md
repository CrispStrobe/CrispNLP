# CrispFolio additions and sentence experiments

[Reproduce the probes](../../experiments/README.md) · [Earlier joint results](../joint/README.md) · [Arabic and Hebrew peer comparison](../peer/README.md)

## Arabic vocalization

For the [public Q8 pilot](https://huggingface.co/cstr/CrispTashkeel-GGUF) and [original Ichkil](https://huggingface.co/cstr/ichkil-GGUF), see the paired comparison below. The newer [independent readers](standalone/README.md#source-conditioned-gru) train on up to 3,118,491 screened words without Ichkil weights or teacher outputs. The [adapted reader](standalone/README.md#separate-word-ending-weights) starts from Ichkil. These research systems use separate files and C++ decoding. The [eight-work calibration study](standalone/README.md#calibrating-the-reader-scores) reports fixed settings and same-edition calibration separately, with three disjoint samples on a common test suffix.

### Published checkpoints

We reran both published Q8 models on the [66 frozen reports](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/docs/validation/nlp/vowels/README.md#frozen-comparison-on-later-devotional-editions). Every per-book score reproduced. The [paired counts by report](paired.json) identify where the systems complement one another. The target is exact agreement with a supplied reading including bare letters and endings. A legitimate extra vowel can count as a disagreement with a partially marked edition.

| Outcome | Words |
|---|---:|
| Both correct | 4,966 |
| Only Crisp Tashkeel correct | 185 |
| Only Ichkil correct | 779 |
| Both incorrect | 458 |
| Of those, identical incorrect outputs | 199 |

On these 6,388 words, perfect knowledge of the answers would let a selector get 5,930 whole words right (92.83%). Mixing a prefix and the final letter from the two alternatives can reach 5,947 (93.10%). Choosing independently at each letter can reach 5,962 (93.33%). Passing 95% takes 6,069 hits. A system limited to these letter choices needs at least 107 additional words with a new prediction even after making every possible correct selection. None of those hypothetical choices are predictions by a trained model.

The pilot and Ichkil get 5,151 and 5,745 words right respectively. Keep Ichkil preferred. One work supplies 5,174 targets. Training includes related material from al-Kāfī and we cannot rule out exposure in external models. These reports support a development comparison only.

### Native reference

The [one-epoch width-32 fit](metrics.json) used 66,626 parameters and 40,825 distinct unpointed lexical keys. The [C++ comparison](quantized.json) matched all decoded F32 letters on the 66 reports. The maximum absolute logit difference for the first 173 nonpadding positions of the development probe was 0.00000191. The probe checks the two final output heads. It does not measure individual intermediate tensors.

| GGUF | File bytes | Words changed from F32, including context | Exact scored words |
|---|---:|---:|---:|
| F32 | 1,029,664 | 0 | 2,280 |
| F16 | 899,808 | 1 | 2,280 |
| Q8 | 838,976 | 70 | 2,270 |

### Development fits

The [four-epoch width-64 model with a dictionary signal](marks64.json) reached 3,791 exact words (59.35%). It used 256,098 parameters. The [same run without the signal](nolex64.json) reached 3,809 (59.63%). Dictionary membership cost 18 exact words. Both selected epoch four. This is one seed. Both small tests fall short of the published pilot. The two width-64 models used identical settings apart from the input signal.

The [width-224 run](marks224.json) used 3,046,658 parameters, two attention layers and no added lexical signal. Development selected epoch 13 of 24. [Native F32](quantized224.json) reproduced the reference decisions on all 66 reports with a maximum absolute probe logit error of 0.00000763. The F32 file was 12,189,824 bytes. F16 preserved every word at 6,119,872 bytes. Q8 changed 16 words including context and scored 5,050 exact at 3,274,624 bytes. F32 scored 5,045 (78.98%), trailing the original pilot by 106 and Ichkil by 700. The small Q8 gain is insufficient evidence to prefer lower precision for quality.

### Combining the two published models

We fitted 15 coefficients on 2,210 letter disagreements where one model supplied the reference mark in 86 earlier al-Kāfī development reports. The selector changes individual letters. On [the 66 reports](confidence.json) it corrected 124 words and lost 135 against Ichkil. We kept the coefficients fixed and evaluated [the other 259 eligible reports](reserve.json) from the same editions. The initial comparison takes every fifth eligible report per book from index zero. The remaining reports are disjoint by ID, but share works, formulas and editorial conventions.

| Panel | Scored words | Ichkil exact | Combined exact | Difference |
|---|---:|---:|---:|---:|
| Initial, al-Kāfī books 2–4 | 1,214 | 1,010 | 1,035 | +25 |
| Initial, Kāmil al-ziyārāt | 5,174 | 4,735 | 4,699 | −36 |
| Remaining, al-Kāfī books 2–4 | 2,892 | 2,301 | 2,379 | +78 |
| Remaining, Kāmil al-ziyārāt | 18,709 | 17,182 | 17,072 | −110 |

On the remaining reports, using both systems everywhere improved exact internal readings by 104 and supplied endings by 143, yet lost 32 whole words. Both parts must be correct on the same word. [The C++ reader rule](routed.json) reproduced the book totals. Keeping Ichkil for Kāmil and combining only for the three al-Kāfī editions gives 19,561/21,601 (90.56%) against 19,483 (90.19%). We evaluated this source rule after inspecting the breakdown. Test it on a new edition before extending it. The comparison uses Ichkil at inference and cannot establish that the standalone pilot has overtaken Ichkil.

## Which new materials help?

We checked [CrispFolio source records](https://github.com/CrispStrobe/CrispFolio/tree/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool) and [the dataset history](https://huggingface.co/datasets/cstr/crispfolio-sources/commits/814be38be344f3dd50b5c589ea5f90740e915a71). The [coverage report](cov.json) keeps these questions separate.

- The new Arabic ChainBank and Camel Morph table contains generated forms for 28,230 entries. Across 27,339 eligible PADT development words, 8,552 surface forms have a match and 95 acquire the exact gold lemma absent from the raw training lookup. Removing combining marks raises that last count to 199. The 66 [early Islamic witnesses](https://github.com/CrispStrobe/CrispFolio/blob/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool/eiw_reviewed_editions.json) list 473,087 tokens under CC BY-NC-SA 4.0. We kept them outside the pilot.
- The 5,410 Dodson entries cover the folded gold headword of 23,214 of 23,488 Greek development words including words without projected POS. Only 8,795 input spellings directly match a folded headword. The new lookup supplies 209 additional exact lemmas. Some [later Greek readers](https://github.com/CrispStrobe/CrispFolio/commit/34cd3be8dd24bbabab559415849ff061bc55962b) have noncommercial terms. Keep them separate.
- The [rabbinic registry](https://github.com/CrispStrobe/CrispFolio/blob/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool/otzar_rabbinic_editions.json) reports 1,108 vowel-marked words among 16,457,736 Hebrew-script words. It can provide historical context but very little vowel supervision. We exclude unreviewed OCR from reference labels.

The [supplement check](supplement.json) uses the later [CrispFolio registries](https://github.com/CrispStrobe/CrispFolio/tree/b99448777c6f188ba5f4a42d3681a511bb9b5b93/tool). We verified the registry hashes for [165 Sefaria transcriptions](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/482909f27618ad82aa34b9e8021d7caf67413d25) and [Biur Halacha](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/ed707deee3798b1a90b633e0f2657da2a4bee6cd). Their metadata reports 111 of 3,951,734 and 1 of 472,513 Hebrew-script words with vowel marks, respectively. Prioritize unpointed text adaptation and manual sampling. Keep the public-domain, CC BY and CC BY-SA editions separate.

Four new editions bring the [Greek teaching collection](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/5105033aac2295a3fb24b79516295a1d3d70c324/learning/tier-b) to nine verified readers with 23,647 lines under CC BY-NC 4.0. Across all nine verified TSVs, only 56,898 of 174,628 folded Greek-script sequences match a Dodson headword. This is a spelling check including any Greek headings. It motivates inflected forms and a separate historical evaluation. No teaching text entered the fits.

The lookup comparison uses a case-folded, combining-mark-stripped key. Raw training lookup counts precede overlap screening. The following three independent vocabulary probes count word occurrences found in the named training vocabulary. Printed words can differ from treebank components, especially for Hebrew. The numbers mix segmentation, spelling and domain shift.

| Language and sample | Vocabulary | Seen / sampled |
|---|---|---:|
| Hebrew, Responsa of Rema | Knesset | 86,416 / 242,218 (35.68%) |
| Latin, Corderius translation of On the Divine Names | LLCT | 13,730 / 24,776 (55.42%) |
| Persian, Abu Saʿid, Divan | Seraji | 15,846 / 21,397 (74.06%) |

[Medieval Latin edition](https://github.com/CrispStrobe/CrispFolio/blob/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool/medieval_latin.json) · [Persian source selection](https://github.com/CrispStrobe/CrispFolio/blob/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool/persian_works.json). The Persian sample comes directly from the pinned PDL revision. It is an existing corpus probe. None of these vocabulary probes supplies supervised readings.

## Five-language training checks

We ran one epoch per language on 512 training sentences after screening. The [Arabic](ar.words.json), [Greek](grc.words.json), [Hebrew](he.words.json), [Latin](la.words.json) and [Persian](fa.words.json) records exercise one recurrent layer of width 32, two attention layers and four gated projections. Each scores its full development panel with supplied word boundaries. Hebrew includes aligned BIOSE labels. These small fits verify the training path. They do not measure raw-text accuracy, entity span F1 or valid decoded dependency trees.

### Full fits and native decoding

We trained separate width-160 models with three bidirectional recurrent layers on Colab T4. All five selected epoch 12 of 12 by the development joint edit score. The corpus links give training curves and exclusion counts. Word counts link to decoded F32 C++ scores on the same development sentences. Each model has approximately seven million parameters, including the 32,768-row embedding table.

| Corpus | Fit sentences | Words | UPOS | Lemma | Features | All three | UAS | LAS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Latin LLCT](fit/la.json) | 6,835 | [20,685](fit/la.native.json) | 99.45% | 96.66% | 95.36% | 92.86% | 94.55% | 92.22% |
| [Persian Seraji](fit/fa.json) | 4,791 | [14,474](fit/fa.native.json) | 95.79% | 95.85% | 94.59% | 91.23% | 84.88% | 78.86% |
| [Greek MACULA](fit/grc.json) | 5,533 | [20,244](fit/grc.native.json) | 97.71% | 88.23% | 90.52% | 83.43% | — | — |
| [Arabic PADT](fit/ar.json) | 6,072 | [27,339](fit/ar.native.json) | 95.20% | 75.51% | 88.38% | 70.55% | 82.40% | 74.80% |
| [Hebrew Knesset](fit/he.json) | 991 | [5,061](fit/he.native.json) | 89.03% | 85.32% | 78.58% | 69.41% | 75.09% | 67.64% |

All inputs have supplied sentence and word boundaries, including expanded clitics. For the four word measures we require reference POS and lemma, exclude PUNCT and SYM, and count an empty feature bundle as a specific target. We score the actual lemma string. Multiple edits can produce the same lemma, so the joint score can exceed canonical edit accuracy. The native lemma selection table below uses different eligibility rules. The scores above do not establish superiority over existing raw-text models.

Every tested head agreed with the PyTorch choices before tree decoding on the first ten development sentences per language (1,283 words total). The full native run checked all 2,626 trees for one correctly labelled root and absence of cycles. Unlabelled attachment (UAS) requires the correct governor. Labelled attachment (LAS) also requires the full relation. Both include punctuation. The Greek projection has no dependency labels. On Hebrew, 64 of 78 predicted entity spans exactly matched 148 reference spans (56.64% F1) using the four supported entity types. This leaves 84 misses.

### Native correction using repeated training examples

We built one dictionary per language using only the screened fit. The key is the exact printed form and predicted UPOS. A key qualifies when it occurred at least twice with a single lemma in training. The C++ filter changes only the lemma. We checked every other field against the unmodified output and reproduced all five baseline totals.

| Panel | Lemmas fixed / lost | Final lemma | Joint fixed / lost | Final joint | Joint gain |
|---|---:|---:|---:|---:|---:|
| [Latin](fit/la.restore.json) | 247 / 1 | 97.85% | 199 / 0 | 93.83% | +199 |
| [Persian](fit/fa.restore.json) | 180 / 21 | 96.95% | 161 / 13 | 92.25% | +148 |
| [Greek](fit/grc.restore.json) | 212 / 1 | 89.28% | 153 / 0 | 84.18% | +153 |
| [Arabic](fit/ar.restore.json) | 3,348 / 47 | 87.58% | 2,918 / 0 | 81.23% | +2,918 |
| [Hebrew](fit/he.restore.json) | 226 / 4 | 89.71% | 139 / 1 | 72.14% | +138 |

The largest effect was on PADT. Its lemma spelling often differs substantially from the input. The neural edit head only keeps 2,048 scripts. An explicit lemma can recover a reading outside that inventory. All 47 Arabic lemma regressions occurred on words with another field already incorrect. Persian and Hebrew also lost previously correct joint readings. None of the five models reached 95% joint accuracy. Keep this option experimental until it is evaluated with predicted boundaries on independent works.

## Native lemma selection

We used [the existing analyzer](https://github.com/CrispStrobe/CrispNLP/tree/cfe33950f2ec21328f57ce234fa0b21787b3a979) and its pinned [CrispEmbed runtime](https://github.com/CrispStrobe/CrispEmbed/tree/639e6d40d1c65d539fc3c35358f1fb2e495126bc). We trained the split and fallback lemma models after excluding matching development passages. The Arabic lemma ranker uses the vocalized setting. The first three configurations reproduced byte for byte with the new C++ option disabled. Each table row links to the two native reports. The prior column in those reports uses the original analyzer without the lemma layer. Cross-row differences are net changes.

| Dictionary choice | Greek lemmas / 20,244 | Greek joint / 17,265 | Arabic lemmas / 19,076 | Arabic joint / 16,883 |
|---|---:|---:|---:|---:|
| None | [19,249](grc.baseline.tsv) | 14,906 | [17,449](ar.baseline.tsv) | 13,300 |
| New source alone | [19,280](grc.extra.tsv) | 14,909 | [17,410](ar.extra.tsv) | 13,274 |
| Existing inflections | [19,704](grc.folio.tsv) | 15,156 | [17,122](ar.folio.tsv) | 13,084 |
| Existing first, then new source on misses | [19,715](grc.layered.tsv) | 15,158 | [17,113](ar.layered.tsv) | 13,080 |

The optional Dodson fallback adds eleven exact Greek lemmas and two complete readings to the existing dictionary on this panel. Test a new work before adopting this as a default. Keep the Arabic ranker without the additional dictionaries. Generated forms are candidates for review, and forcing the unique dictionary lemma degraded performance here.

This diagnostic stops at the lemma layer. The Greek lemma panel excludes 3,244 rows without projected POS. The Arabic surface panel omits clitic components. Both joint columns require an annotated feature bundle. The [expanded-word audit](../words/README.md) and later context and paradigm passes have different inputs or scoring rules.
