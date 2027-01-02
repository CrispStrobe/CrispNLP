# Standalone Arabic vowel restoration

[Reproduce the experiments](../../../experiments/README.md#standalone-arabic-restoration) · [Earlier comparison](../README.md#arabic-vocalization)

The independent experiments start with the [CrispTashkeel Q8 pilot](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) or train a new reader from scratch. They use no Ichkil weights or outputs for training or prediction. The adapted experiments start with [Ichkil](https://huggingface.co/cstr/ichkil-GGUF). We compare both families against original Ichkil. Exact-word agreement requires **the complete reference word**, including endings and absence of marks at bare positions on scored words.

For the latest eight-work comparisons see [output fitting](#fitting-the-output-layer), [edition embeddings](#fitting-the-gru-to-an-edition), [repeated words](#evidence-from-repeated-words), [reader calibration](#calibrating-the-reader-scores), [word context](#word-sequence-context), [separate ending weights](#separate-word-ending-weights) and [the new independent GRU](#source-conditioned-gru). For results on entire books see [the two protected volumes](#complete-protected-volumes). The panels have different annotation conventions and word distributions.

## More training evidence

The [screened sources](sources.json) come from [CrispFolio](https://github.com/CrispStrobe/CrispFolio/blob/3ff113de0e25ff1dd6245eaef63c903d19d373f7/tool/arabic_vocalized_index.json). We checked each CSV against its digest and passage count. The table counts only words with at least one recognized mark and no unsupported combination. Unmarked words supply context. We exclude sparse reports with marks on fewer than 85% of words.

| Source | Passages retained | Scored words for fitting |
|---|---:|---:|
| Original training sources after additional screening | 9,385 | 83,215 |
| Al-Ṭūsī volumes 1–4 and six al-Kāfī books from volumes 5 and 7 | 637 | 32,846 |
| Seven Hadith API collections | 30,073 | 1,865,525 |
| Total | 40,095 | 1,981,586 |

We excluded the original pilot development, control and test passages, the initial and remaining reader panels, and al-Ṭūsī volume 5. We also screened al-Kāfī volume 7 book 7 against the pilot training data, protected passages and earlier retained reports from the book. Only 7 of 144 reports survived. We reserved those before fitting. The screen rejects a matching normalized report or any shared eight-word sequence. It also removes exact normalized duplicates from the new training mix. Repeated phrases shorter than eight words can still cross splits.

The context model uses [the original pilot development set](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/tools/diacritics/train/arabic_sources.json) to learn 21 coefficients for internal letters and a separate 21 for endings. The C++ index takes 34,390,973 bytes on disk. The [fitted comparison](context.json) reproduces the original pilot counts for each book on [66 reports](../confidence.json) and [259 other reports](../reserve.json). The second set shares works and editorial conventions with the first. Both sets have been used for development before. The new small book shares an author and series with some training material.

| Reports | Words | Pilot | With context | Corrected | Lost | Net | Ichkil |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial 66 | 6,388 | 80.64% | 83.25% | 326 | 159 | +167 | 89.93% |
| Remaining 259 | 21,601 | 80.79% | 83.07% | 1,124 | 630 | +494 | 90.19% |
| Additional 7 | 321 | 74.45% | 81.00% | 28 | 7 | +21 | Unmeasured |

Each book gained exact words in each comparison. On the 259 reports the context model improved internal readings by 471 and supplied endings by 203. It missed 3,656 complete readings, including 630 regressions. The result remains 1,538 words behind Ichkil. Use the same development split for fitting and keep all three panels outside future training. The small additional book cannot establish independent generalization.

## Short spelling patterns

The [pattern comparison](patterns-context.json) adds three inputs per candidate label to the context calibration. The C++ classifier trains from scratch on spelling, letter position, surrounding characters, word edges and short contexts across word boundaries. It trains on the same passages and uses no previous gold mark. The signed-byte table takes another 15,728,666 bytes on disk. The classifier and context index together add about 47.8 MiB beyond the pilot. This is file size. The in-memory index also has lookup overhead.

| Reports | Pilot exact | Context exact | With patterns | Accuracy | Fixed / lost against pilot | Net against pilot |
|---|---:|---:|---:|---:|---:|---:|
| Initial 66 | 5,151 | 5,318 | 5,358 | 83.88% | 392 / 185 | +207 |
| Remaining 259 | 17,451 | 17,945 | 18,059 | 83.60% | 1,336 / 728 | +608 |
| Additional 7 | 239 | 260 | 265 | 82.55% | 34 / 8 | +26 |

On the 259 reports the pattern version improves 522 internal readings and 361 supplied endings over the original pilot. It still trails Ichkil by 1,424 exact words. The largest shortfall is in Kāmil al-ziyārāt (15,788 against 17,182). The three al-Kāfī books together reach 2,271 against 2,301. Splitting the work-level scores matters when judging the remaining gap. These are development results. No general accuracy claim follows from the aggregate.

## Verification and limits

A second hosted CPU run rebuilt the index, retrained the pattern classifier and calibration, and reproduced the complete pattern report byte for byte. Both modes passed the native dictionary checks. A small synthetic CPU test exercised both neural training stages, exported a Q8 file and checked alignment and unmodified labels across multiple inference windows with neutral correction coefficients. No full-size replacement neural network was trained for this result.

## Keeping independent stretches of related texts

We ran a second screening policy on the same ten related Thaqalayn books. The original filter rejected an entire report on any eight-word match. The new option removes the union of **all** matching eight-word spans, including overlapping matches. It rejects exact matches, keeps only uninterrupted stretches of at least eight words, then repeats the exclusion, duplicate and marking checks. Cuts never create new neighbors. The pilot, Hadith API sources, calibration set and evaluation passages stayed fixed.

The [new inventory](spans/sources.json) contains 317,726 marked training words from the related books, up from 32,846. That adds 284,880 readings for 2,266,466 in total. The [matched run with spelling patterns](spans/patterns-context.json) uses the same published Q8 network and the same learning procedure as before. The context index grows to 40,190,470 bytes. This is a different training selection, so report the screening method with the scores. Related texts may share paraphrases, names and formulas shorter than eight words with the references.

| Panel | Original screening | After cuts | Net |
|---|---:|---:|---:|
| Initial 66 | 5,358 | 5,410 (84.69%) | +52 |
| Remaining 259 | 18,059 | 18,323 (84.82%) | +264 |
| Additional 7 | 265 | 276 (85.98%) | +11 |

On the remaining reports Kāmil gains 233 words and the three al-Kāfī books gain 31 in total. The initial book 3 sample loses three words. Keep both configurations available for comparison. These measurements do not establish accuracy on unseen authors.

## C++ neural classifier

The [additional network](../../../experiments/arabic_net.h) trained on CPU from random initialization. It uses the same screened text as the preceding run. Its 64 hidden units combine embeddings of letter sequences, word position and nearby words. We reload its signed-byte embeddings before fitting the final correction on the same 86 development reports. The [measured comparison](spans/patterns-network-context.json) uses the original Q8 pilot, context dictionary, spelling classifier and new network together. The base LSTM is unchanged. No per-book rule is used.

| Reports | With cuts and spelling patterns | With the network | Net | Ichkil |
|---|---:|---:|---:|---:|
| Initial 66 | 5,410 | 5,440 / 6,388 (85.16%) | +30 | 5,745 |
| Remaining 259 | 18,323 | 18,398 / 21,601 (85.17%) | +75 | 19,483 |
| Additional 7 | 276 | 277 / 321 (86.29%) | +1 | Unmeasured |

Against the previous standalone version before cuts, the new system gets 339 more exact words on the 259 reports. Against the plain pilot it fixes 1,692 words and loses 745. The network adds 16,788,962 bytes to the model files. The context index and both classifiers together occupy about 69.3 MiB on disk beyond the pilot. The live embedding table expands to float32.

| Subset of the 259 reports | New system | Ichkil | Net |
|---|---:|---:|---:|
| al-Kāfī, three books | 2,324 / 2,892 (80.36%) | 2,301 (79.56%) | +23 |
| Kāmil al-ziyārāt | 16,074 / 18,709 (85.92%) | 17,182 (91.84%) | −1,108 |

On the initial al-Kāfī reports the difference is +8 (1,018 against 1,010). The book 3 subset of the 259 reports still trails by one word. These are small, related subsets used for development. The positive differences do not establish superiority on new works.

### Which Kāmil words still fail?

We count exact unpointed spellings in marked training examples. Each error is assigned to exactly one column. The ending is the last Arabic letter.

| Training occurrences | Targets | Correct | Only ending wrong | Only internal marks wrong | Both wrong |
|---|---:|---:|---:|---:|---:|
| 0 | 840 | 402 | 44 | 320 | 74 |
| 1–4 | 825 | 545 | 85 | 158 | 37 |
| 5 or more | 17,044 | 15,127 | 809 | 864 | 244 |

Frequent words account for 1,917 of 2,635 errors (72.75%). Unseen words have a higher error rate, especially on internal marks. For frequent forms, test alternative complete readings in sentence context and inspect disagreements with the reference edition. These counts describe the standalone model's errors. They cannot identify which particular words Ichkil got right.

A hosted Linux run trained the network, scored all three panels and passed the small dictionary, overlap, Q8 and native window tests. The saved source counts reproduced exactly across the two runs with cuts. The [training recipe](../../../experiments/README.md#additional-training-text-and-c-network) keeps this path optional.

## Word context and orthography

The [complete-reading audit](spans/ambiguity.json) distinguishes missing words from missing readings. Of the 2,635 Kāmil errors above, 438 had unseen spellings and 501 had known spellings with unseen reference readings. The remaining 1,696 had the reference reading in training, but only 75 had that as their sole reading. The model produced an unattested reading on 407 of those 1,696 words.

We trained a [word encoder](spans/word-training.json) on the same 2,266,466 readings. The network sees up to four words on either side. Its 8,573,489 bytes supplement the existing classifiers. The best development checkpoint matched all modeled slots on 5,673 of 7,282 words after adaptation, up from 5,565 before adaptation. This checkpoint metric omits some positions on long words. The [native decoder comparison](spans/words-context.json) below includes every position.

| Panel | Previous | With word context | Exact | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Initial 66 | 5,440 | 5,487 / 6,388 | 85.90% | 109 | 62 |
| Remaining 259 | 18,398 | 18,565 / 21,601 | 85.95% | 356 | 189 |
| Additional 7 | 277 | 282 / 321 | 87.85% | 7 | 2 |

On the 259 reports the model gained 43 internal readings and 138 supplied endings. These counts overlap. Kāmil gained 153 words. The three al-Kāfī books gained 14 in aggregate, with a one-word drop on book 3. The 375-word development check found a maximum absolute score difference of 0.00000859 between PyTorch and C++ and identical decisions on all 3,375 slots.

### Explicit fatḥa on lām before alif

The [spelling comparison](spans/explicit-la.json) applies a single optional output convention to the same word model. It moves or restores fatḥa in لَا without changing the reference. On the 259 reports Kāmil moved from 16,227 to 16,547 and al-Kāfī fell from 2,338 to 2,233. Overall the option fixed 324 words and broke 109, reaching 18,780 (86.94%). The initial panel gained 55 and the additional book lost 10. We chose the option after inspecting disagreements on Kāmil, so its score there is exploratory. Leave it off unless the requested edition uses this convention.

The [training and inference recipe](../../../experiments/README.md#word-context-in-the-native-decoder) describes the feature layout, spelling option and reproduction checks. All panels here remain development data. The al-Ṭūsī control volume remains outside this comparison.

## Complete readings

The [second pass](spans/rank.json) compares the first prediction with complete training readings for ambiguous spellings. It uses neighboring predictions from the first pass. The scorer saw 5,538 development words with multiple candidates and a reachable reference. The evaluation counts every scored word, including those outside the candidate set. All 28,310 scored native outputs matched the Python reference. This agreement checks the implementation. The exact matches with the editions are lower.

| Panel | Word context | With ranking | Exact | Corrected | Lost | Ichkil |
|---|---:|---:|---:|---:|---:|---:|
| Initial 66 | 5,487 | 5,495 / 6,388 | 86.02% | 44 | 36 | 5,745 |
| Remaining 259 | 18,565 | 18,639 / 21,601 | 86.29% | 194 | 120 | 19,483 |
| Additional 7 | 282 | 283 / 321 | 88.16% | 2 | 1 | Unmeasured |

On the 259 reports the ranked model gained 241 exact words over the earlier standalone model and 1,188 over the pilot. The three al-Kāfī books together reached 2,367/2,892, ahead of Ichkil by 66. Kāmil reached 16,272/18,709, behind by 910. Overall, 844 words separate this model from Ichkil and 1,882 from the first count above 95%. None of these comparisons establishes accuracy on a new work.

The [optional spelling rule after ranking](spans/rank-style.json) moved Kāmil to 16,559 and al-Kāfī to 2,261, for 18,820/21,601 (87.13%) overall. Applying it to the additional book lost ten words. These differences depend on editorial practice and the rule was developed on known disagreements.

The table contains 2,091,146 contexts and adds 114,447,166 bytes on disk. Live C++ memory also includes the hash index. For smaller deployments, omitting this table costs 74 exact words on the 259 reports. The [recipe and launcher](../../../experiments/README.md#complete-readings) support either choice. Hosted CPU tests covered invalid models, block boundaries, Q8 export, all four feature widths, the optional spelling convention and synthetic ranking decisions.

## Recurrent base comparison

We tested two replacements for the original pilot. The [fresh model](recurrent/neural.json) trains from random weights on the screened 2,266,466 readings for ten epochs. It then adapts to 400,941 marked words from the pilot and related books for six epochs. The [fine-tuned pilot](recurrent/adapted.json) starts with the published Q8 weights and trains on the same smaller set for four epochs. We retain the earliest checkpoint with the best development word count, including the unmodified starting point for the pilot.

### Export checks

We compared the same 332 padded development windows in PyTorch and C++ on the training host, then compared native float and Q8 predictions. These windows match training-time selection. The following counts are diagnostics. Normal inference uses overlapping unpadded windows.

| Model | Width | Bytes in Q8 | PyTorch exact | C++ float exact | C++ Q8 exact | Q8 corrected / lost |
|---|---:|---:|---:|---:|---:|---:|
| Fresh | 256 | 5,452,352 | 6,215 | 6,215 | 6,213 | 3 / 5 |
| Fine-tuned pilot | 192 | 3,081,536 | 5,801 | 5,801 | 5,806 | 7 / 2 |

The [precision report](recurrent/precision.json) covers all 27,873 eligible positions in 7,282 words. Float export changed zero decisions, with maximum absolute logit differences below 0.000026 for both models. Q8 changed 18 and 12 labels respectively, with maximum differences of 0.1785 and 0.1722. Separate synthetic checks covered importing both weight formats and matching native predictions across window boundaries.

### What transferred

On 259 reports the fresh Q8 model matched 16,988 whole words. Adding the [context index and spelling classifier](recurrent/neural-patterns-context.json) increased that to 17,602. The earlier ranked system had 18,639. The fresh model alone supplied 16,721 correct reference endings against 16,375 for the ranker, yet its internal readings fell from 19,549 to 17,529. That prompted a separate experiment in which the first pass retains control over which letters have marks. We inspected this panel before designing the revision rule, so it remains development evidence.

### Native model selection

The [native development scores](recurrent/words-context.json) were 5,839 for the pilot, 5,923 for the fine-tuned pilot and 6,240 for the fresh model out of 7,282. The fresh model won the development comparison. The [compact comparison](recurrent/compact.json) and [refitted word model](recurrent/replacement.json) show why replacing the pilot everywhere is risky.

| Base or correction | Initial 66 | Remaining 259 | Additional 7 |
|---|---:|---:|---:|
| Original pilot | 5,151 | 17,451 | 239 |
| Fine-tuned pilot | 4,759 | 16,020 | 265 |
| Fresh Q8 | 5,046 | 16,988 | 289 |
| Previous word correction | 5,487 | 18,565 | 282 |
| Refitted word correction on fresh Q8 | 5,284 | 17,752 | 295 |

The refitted correction improved all three al-Kāfī books together by 148 words on the 259 reports (2,486 against 2,338). It lost 961 on Kāmil. The additional book shares training conventions and has only 321 scored words.

## Compact two-pass model

The [new comparison](recurrent/revision.json) keeps the first model’s choice of which letters bear marks. At letters where both models predict a nonempty mark, use the fresh model’s label. At all other letters, keep the first prediction. Both models receive the same bare input. The first pass can be the original pilot alone or one of the larger corrected models.

| First pass | Initial 66 | Remaining 259 | Additional 7 |
|---|---:|---:|---:|
| Original pilot, then revision | 5,659 / 6,388 (88.59%) | 19,084 / 21,601 (88.35%) | 278 / 321 (86.60%) |
| Word context, then revision | 5,605 (87.74%) | 18,928 (87.63%) | 288 (89.72%) |
| Ranked, then revision | 5,603 (87.71%) | 18,924 (87.61%) | 289 (90.03%) |
| Ichkil | 5,745 (89.93%) | 19,483 (90.19%) | Unmeasured |

The compact pair corrected 2,053 original pilot errors and lost 420 previously correct words on the 259 reports. It gained 445 exact words over the earlier ranker. Kāmil reached 16,789 against Ichkil’s 17,182 and the three al-Kāfī books reached 2,295 against 2,301. This leaves 399 words to draw level overall and 1,437 to exceed 95%. The small additional book favored the fresh base with the word correction. Neither development selection nor these retrospective comparisons establish accuracy on an unseen edition.

### Packaging and remaining errors

The [single-command check](recurrent/compact-check.json) verifies both digests and compares the output byte for byte with the two-process route across all three panels. The two GGUF files total 8,533,888 bytes. This is file size. Both models run at inference, and neither latency nor peak memory was measured. The [compact recipe](../../../experiments/README.md#compact-arabic-model) uses no correction table.

| Remaining errors | Initial 66 | Remaining 259 | Additional 7 |
|---|---:|---:|---:|
| Wrong mark on a marked letter only | 489 | 1,650 | 16 |
| Missing or extra mark only | 201 | 702 | 26 |
| Both | 39 | 165 | 1 |

A compound shadda and vowel label counts as one mark. The table compares nonempty labels separately from the decision to supply a label. On the 259 reports the explicit fatḥa convention gained 25 words on Kāmil but lost 51 on al-Kāfī. It reduced the aggregate to 19,058. The option stays off by default.

## Vowel choice and spelling

The [score comparison](choices/choices.json) tested four weights for adding the pilot's scores to the reviser’s scores at letters where both supplied marks. Among these weights, 0.25 led on development, with 6,192/7,282 exact words against 6,177 for the original compact pair. On the 259 reports it dropped from 19,084 to 19,081. Forcing the best nonempty prediction whenever the pilot supplied a mark also lost four words. The default combination stays unchanged.

In the Kāmil disagreements we observed extra sukūn after matching vowels and missing fatḥatan on final alif. The optional [vowel spelling comparison](choices/vowel-spelling.json) keeps the same model files and evaluates both rules separately and together. The rules came from observed disagreements, so these panels are development evidence.

| Reports | Original compact | Long ī and ū only | Final alif only | Both | Fixed / lost |
|---|---:|---:|---:|---:|---:|
| Initial 66 | 5,659 | 5,672 | 5,667 | 5,680 / 6,388 (88.92%) | 21 / 0 |
| Remaining 259 | 19,084 | 19,140 | 19,117 | 19,173 / 21,601 (88.76%) | 90 / 1 |
| Additional 7 | 278 | 278 | 279 | 279 / 321 (86.92%) | 1 / 0 |

The two spelling changes raised Kāmil to 16,867/18,709 and the three al-Kāfī books to 2,306/2,892 on the 259 reports. This leaves Kāmil 315 behind Ichkil and al-Kāfī five ahead. Combined, 310 words separate the option from Ichkil and 1,348 from the first count above 95%. The [CLI](../../../experiments/README.md#vowel-spelling-and-score-comparisons) keeps this option separate from the earlier lām-alif convention.

## Held-out volumes

We applied the frozen compact models to both volumes of *ʿUyūn aḫbār al-Riḍā*. These are the [published pilot’s original test volumes](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/docs/validation/nlp/vowels/README.md). Their passages were protected during screening and the two spelling rules were fixed before this comparison. Both volumes belong to one work. They are an existing benchmark and cannot establish a general accuracy claim.

The [full-volume report](choices/uyun.json) covers 954 reports. We reproduced the pilot’s counts separately on each volume. We used the native C++ scores on normalized Arabic and applied the same two-pass decision and spelling rules in the evaluator. On the three development panels we checked the spelling rule against the C++ output at every word.

| Volume | Scored words | Original pilot | Fresh model | Compact pair | Pair with spelling |
|---|---:|---:|---:|---:|---:|
| 1 | 72,517 | 39,018 | 42,503 | 42,531 | 42,647 |
| 2 | 73,689 | 43,364 | 47,897 | 47,899 | 48,045 |
| Total | 146,206 | 82,382 (56.35%) | 90,400 (61.83%) | 90,430 (61.85%) | 90,692 (62.03%) |

The compact pair fixed 10,980 of the pilot’s errors and lost 2,932 previously correct words. The spelling option gained another 262 exact words. Ichkil was not evaluated on this split.

Among the compact pair’s 55,776 missed words, 33,066 had only missing or extra marks, 16,095 had only wrong labels at marked positions, and 6,615 had both. With the pilot’s placement fixed, even perfect vowel selection could reach only 106,525/146,206 (72.86%). A placement mismatch counts against exact agreement whether it reflects an editorial convention, partial marking or a linguistic mistake. These aggregate counts cannot distinguish the causes.

## Learned placement

The [optional C++ classifier](../../../experiments/README.md#learned-placement) uses two ensembles totalling 135,557 bytes. The first learns placement from the screened 400,941 words in the pilot and related books. The second calibrates the predictions on 86 al-Kāfī development reports. With five folds by report, the selected threshold of −0.5 produced 6,388 exact development words out of 7,282, compared with 6,200 for compact with vowel spelling. Those development counts include threshold selection. They do not measure transfer.

The [paired report](choices/placement.json) uses the frozen threshold and the same final vowel spelling rules on both sides. A word is correct only when all letters match, including bare positions. Fixed and lost count words that moved into or out of exact agreement.

| Reports | With spelling | With placement and spelling | Fixed | Lost | Net |
|---|---:|---:|---:|---:|---:|
| Initial 66 | 5,680 | 5,575 / 6,388 (87.27%) | 84 | 189 | −105 |
| Remaining 259 | 19,173 | 18,875 / 21,601 (87.38%) | 254 | 552 | −298 |
| Additional 7 | 279 | 295 / 321 (91.90%) | 16 | 0 | +16 |
| ʿUyūn, 954 | 90,692 | 92,120 / 146,206 (63.01%) | 4,559 | 3,131 | +1,428 |

On the 259 reports the three al-Kāfī books gained 102 words to reach 2,408/2,892, 107 ahead of Ichkil. Kāmil lost 400 to reach 16,467/18,709. The default stays unchanged. Selecting a different decoder for each work after seeing its answers would overstate the result.

The ʿUyūn gains were 459 and 969 words in volumes 1 and 2. Before the classifier the spelling option supplied 41,345 marks on bare reference positions and missed 7,969 marked positions. Of the extra marks, 18,947 were internal fatḥas and 8,788 internal sukūns. These are counts of letters within scored words. Entirely bare reference words are excluded. Both partial vocalization and editorial choices could affect these counts. The number of words with the correct pattern of marked positions rose from 106,750 to 108,747. Even perfect mark choice with those positions would leave 37,459 errors.

A hosted CPU build passed the dictionary and malformed model checks. Replaying both native GGUF score streams through the C++ trees matched LightGBM's raw calibration scores with maximum absolute error zero on 726,885 letters. Every placement decision agreed. A separate live run on the seven additional reports verified the final rendered text against the evaluator and a shell smoke test exercised the launcher. Neither held-out volume was used to fit the classifier or choose its threshold. The al-Ṭūsī control remains reserved.

## Weighted vowel training

The [training run](choices/choice.json) continued from the compact reviser. It reduced the loss on bare positions to one tenth and gave word endings 1.5 times the usual weight. On a T4 the best of seven additional epochs was the second epoch on all 2,266,466 words. It scored 6,092/7,282 in padded development windows, up from 6,084. Four epochs on the 400,941 words in the closer books did not beat it.

The [native Q8 comparison](choices/choice-native.json) used the original pilot, overlapping windows and the same final vowel spelling rules on each side. The two-pass rendering matched the single command on the seven additional reports. This trial uses no placement classifier.

| Reports | Original reviser | Weighted reviser | Fixed | Lost |
|---|---:|---:|---:|---:|
| Development 86 | 6,200 | 6,219 / 7,282 | 101 | 82 |
| Initial 66 | 5,680 | 5,690 / 6,388 | 77 | 67 |
| Remaining 259 | 19,173 | 19,173 / 21,601 | 220 | 220 |
| Additional 7 | 279 | 277 / 321 | 1 | 3 |

The weighted reviser changed 721 scored words on the 259 reports. It gained five exact words on al-Kāfī and lost five on Kāmil. Internal agreement rose by 25 words and agreement on supplied endings fell by 18 letters. We kept the original reviser. We did not run this candidate on either ʿUyūn volume or the al-Ṭūsī control.

## Edition calibration

A [C++ edition profile](../../../experiments/README.md#fitting-an-edition-profile) uses a pointed sample from the same edition. We grouped the three al-Kāfī books in volume 2 together and treated Kāmil separately. The original 66 reports were available for calibration. Before fitting, we compared their normalized text against all 259 remaining reports. We dropped any calibration report that shared an exact passage or a contiguous eight-word sequence with the remaining reports. We retained all 259 evaluation reports. The al-Ṭūsī control and both ʿUyūn volumes supplied no calibration examples.

The [profile report](choices/edition.json) records the supervision cost. Of the 53 Kāmil reports, 44 overlapped. On the nine retained reports the two decoders got 565 and 558 of 609 words right. The fitter chose compact spelling and found no repeated correction that met its thresholds. For al-Kāfī we retained all 13 reports. Learned placement got 1,070 of 1,214 words right, compared with 1,028 for compact spelling. Its 460-byte profile contains ten whole-word, eight internal and three local corrections.

| Evaluation text | Words | Compact spelling | Always use placement | Sample chooses decoder | Also apply corrections |
|---|---:|---:|---:|---:|---:|
| Kāmil | 18,709 | 16,867 | 16,467 | 16,867 | 16,867 |
| al-Kāfī book 2 | 2,322 | 1,839 | 1,916 | 1,916 | 1,931 |
| al-Kāfī book 3 | 195 | 171 | 174 | 174 | 176 |
| al-Kāfī book 4 | 375 | 296 | 318 | 318 | 324 |
| Total | 21,601 | 19,173 (88.76%) | 18,875 (87.38%) | 19,275 (89.23%) | 19,298 (89.34%) |

The profiles fixed 138 words and lost 13 against compact spelling. Choosing a decoder supplied 102 of the 125 net gains. Corrections supplied 23, including four on the 1,370 al-Kāfī words whose bare forms were absent from the sample. Total al-Kāfī agreement reached 2,431/2,892 (84.06%). The original Ichkil comparison scored 19,483/21,601 overall and 2,301/2,892 on al-Kāfī. Only CrispNLP received edition calibration here. The comparison uses familiar development reports and cannot establish superiority on unseen works. Shorter repeated phrases can remain.

The hosted test fitted profiles directly from normalized Arabic, ran the native executable on bare reports and compared the decoded letters and marks with a separate replay of the cached scores and exported rules. Both frozen baselines matched their earlier counts. The profiles are private model artifacts.

### Sample size and recovered passages

A second hosted run reproduced the complete profile report byte for byte. The [sample-size experiment](choices/edition-scale.json) used prefixes of the retained reports in corpus order. Each cell gives the number of pointed calibration words followed by the number of exact evaluation words. Evaluation uses the same 2,892 al-Kāfī and 18,709 Kāmil words throughout.

| Sample per edition | al-Kāfī labels → exact | Kāmil labels → exact |
|---|---:|---:|
| First report | 28 → 2,408 | 64 → 16,467 |
| First three reports | 86 → 2,408 | 173 → 16,867 |
| First five reports | 271 → 2,448 | 310 → 16,867 |
| All disjoint reports | 1,214 → 2,431 | 609 → 16,867 |
| Include recovered passages | 1,214 → 2,431 | 4,095 → 16,889 |

One Kāmil report picked the poorer decoder and cost 400 words. The five-report al-Kāfī sample happened to beat the full sample. These prefixes come from a single ordering. They cannot establish a minimum sample size or justify choosing a different cutoff for each book.

For the last row, we cut the union of matching eight-word spans from the 44 excluded Kāmil reports and kept 58 separate fragments of at least eight words. We checked each fragment against the protected keys before fitting. The 915-byte Kāmil profile kept compact spelling and learned 46 edits. It fixed 36 words and lost 14. The al-Kāfī sample was unchanged.

With 5,309 labeled words the expanded profiles reached 19,320/21,601 (89.44%), a net 147 gain over compact spelling and 163 behind the original Ichkil result. This follow-up was prompted by the first experiment's exclusions. The reported counts cover familiar passages with same-edition supervision. The smaller samples used native fitting and replayed predictions. Both full profiles and the expanded Kāmil profile also passed live C++ decoding checks. The hosted build rejected malformed profile files.

### Compact CPU cost

The [Linux CPU comparison](choices/compact-speed.json) used the first eight remaining reports, comprising 431 words and 1,499 letters. The benchmark launched a new native process for every run. It included model loading and decoding, warmed the filesystem cache once per model, then alternated the order over three timed repeats. Peak resident memory is the maximum reported by Linux `wait4` across those repeats. Each model produced identical text across its own repetitions.

| Decoder | Model files | Median elapsed | Peak resident memory |
|---|---:|---:|---:|
| Compact with spelling | 8,533,888 bytes | 0.846 s | 24.0 MiB |
| Ranked word model | 198,811,495 bytes | 9.020 s | 747.4 MiB |

The compact command completed this short batch about 10.7 times as fast. This comparison excludes edition fitting, the placement trees and profile loading. Longer sessions that reuse loaded weights can have different ratios. These timings do not establish throughput on other hardware.

## Sensitivity to calibration reports

We [enumerated](choices/stability.json) every subset of one, three and five disjoint calibration reports and the complete sample in each edition. The first run rejected an empty calibration record. One of the 13 disjoint al-Kāfī reports had no scored words. We excluded it from subset formation, leaving 12 al-Kāfī and nine Kāmil reports. We kept all 21,601 evaluation words.

The ordinary fitter chooses learned placement if it gains at least one exact calibration word. The optional [stable fitter](../../../experiments/README.md#fitting-an-edition-profile) subtracts the strongest single report's contribution before deciding. Placement must still win. This gives the same choice as removing each report in turn and requiring a win every time. Both modes learn corrections from the whole sample using the decoder they select.

Each row below averages exact words over all subsets of the indicated size. “Below baseline” counts profiles that underperformed compact spelling after applying corrections. Compact spelling got 2,306/2,892 right for al-Kāfī and 16,867/18,709 for Kāmil. The subsets overlap and reuse the same evaluation passages. They measure sensitivity to the available calibration sample.

| Edition | Reports per sample | Samples | Ordinary mean | Stable mean | Below baseline, ordinary → stable |
|---|---:|---:|---:|---:|---:|
| al-Kāfī | 1 | 12 | 2,386.33 | 2,314.67 | 0 → 0 |
| al-Kāfī | 3 | 220 | 2,421.40 | 2,403.52 | 0 → 0 |
| al-Kāfī | 5 | 792 | 2,425.48 | 2,423.01 | 0 → 0 |
| Kāmil | 1 | 9 | 16,776.11 | 16,865.00 | 3 → 1 |
| Kāmil | 3 | 84 | 16,781.58 | 16,843.45 | 35 → 25 |
| Kāmil | 5 | 126 | 16,823.91 | 16,849.30 | 46 → 39 |

On Kāmil, the ordinary rule selected learned placement for 17 of 84 three-report samples. The stable rule selected it four times. Even when the decoder choice was correct, individual edits could hurt. On al-Kāfī, requiring more support gave up some useful switches. With all labeled reports both methods reproduced 2,431 and 16,867 exact words, respectively. Neither result includes recovered fragments.

The hosted C++ test trained both profiles for each of the 1,245 subsets, including the two complete samples. It used the frozen native scores to replay predictions. A separate implementation verified every decoder choice by explicitly removing each report. The live shell commands checked the one-report and full-sample choices and both full-sample scores.

## Rescoring vowel choices

We tested whether the [standalone C++ decoder](../../../experiments/README.md#rescoring-vowels-without-an-edition-sample) can improve without a pointed sample from the target edition. We kept compact spelling's mark positions fixed. At each marked position the scorer compared all fourteen nonempty labels. No edition profile was applied.

The [experiment](choices/rescore.json) compares three choices for each of internal and final letters. In the results, `base` retains the compact mark, `neural` uses both GGUF models' scores and label features, and `counts` adds word and neighboring-word frequencies from the screened training table. The sparse evidence file retained 56,753 entries in 3,208,594 bytes. The trainer fits separate L2-regularized conditional models for internal and final letters on positions where both the reference and the decoder supplied a mark.

Five folds kept whole development reports together. We compared exact words for the nine combinations using out-of-fold predictions on the same 7,282 words. The two highest combinations tied at 6,213 against 6,200 with compact spelling. We used the first in the declared order, `neural/neural`, which needs no count table. We refitted on all development reports before scoring the other panels. The 259 reports lost 42 words of internal agreement despite gaining eight matching endings. This prompted a follow-up that froze internal marks. Of the three combinations leaving them unchanged, `base/counts` led on development with 6,207 exact words.

| Evaluation panel | Words | Compact spelling | Neural, both positions | Counts, endings only |
|---|---:|---:|---:|---:|
| Initial 66 | 6,388 | 5,680 | 5,688 | 5,676 |
| Remaining 259 | 21,601 | 19,173 | 19,119 | 19,161 |
| Additional 7 | 321 | 279 | 279 | 278 |
| ʿUyūn, 954 | 146,206 | 90,692 | 90,620 | 90,661 |

On the 259 reports the neural scorer corrected 193 words and lost 247, including a net loss of 62 on Kāmil. Restricting changes to endings with lexical counts corrected 75 words and lost 87. No combination beat compact spelling on that panel. The follow-up reports all nine combinations for diagnosis. The default stays unchanged. These comparisons use previously examined works. Neither ʿUyūn volume nor the al-Ṭūsī control contributed to training or selection.

The second hosted run reproduced the first scorer's parameter digest and all its paired counts. For each of the two selected variants, live C++ decoding matched the evaluator on 110,393 letters across the three reader panels. The two ʿUyūn volumes used cached native scores with the same evaluator. The C++ checks included malformed parameters. The evidence table and model weights remain outside Git.

## Recurrent model with attention

We added two pre-normalized attention blocks between the original reviser's second bidirectional LSTM and its output projection. Both blocks have four heads and learned residual scales. We trained 1,055,232 parameters and froze the existing 2,184,719 parameters. The 6,594,592-byte Q8 export uses [CrispEmbed's existing attention implementation](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/src/diacritizer.cpp). It needs no runtime patch. See the [training and C++ commands](../../../experiments/README.md#recurrent-model-with-attention).

### Two-pass selection

The [first run](attention/attention.json) initialized both residual scales in each block to zero. This preserves the imported network before training. Each checkpoint was evaluated on unpadded development windows with the same midpoint rule, pilot decisions and vowel spelling as the compact decoder. The initial score was 6,199/7,282. The best of four full-corpus epochs scored 6,175. Restarting from the initialization and adapting on the 400,941 words in closer books reached 6,192 in the first of five epochs. The initial checkpoint won. The results here measure the unchanged mapping after a round trip through the exporter.

The [native comparison](attention/attention-native.json) found no changed scored words on the development or reader panels. In the separate precision test on 332 padded windows, the largest absolute difference between PyTorch and C++ F32 was 0.0000267. All 27,873 scored letter labels agreed. Quantizing the exported model changed 12 letter decisions, correcting three words and losing three. The native test also exercised nonzero attention on a synthetic model. Its maximum F32 score difference was below 0.00000012.

### Single-model selection

We followed up because the standalone reviser could improve at an epoch where the compact decoder lost words. We retrained the attention blocks from zero residual scales on the 400,941 marked words, using the same overlapping context windows for training as for prediction. Each labeled letter contributed to the loss once. The recurrent encoder received each short report at its true length. To measure a network with active attention, this experiment exported the trained epoch with the most exact single-model development words. We kept the original reviser as a separate control.

We repeated the comparison with the earlier training windows, which split at word boundaries and pad short sequences. Training on the [overlapping windows](attention/single.json) used 30,908 windows. The [padded training run](attention/padded.json) used 25,965. Both runs selected epoch three of five. Because the window count also changes the number of parameter updates, this comparison cannot isolate the effect of padding alone.

| Native single-file decoder | Original reviser | Attention, overlapping | Attention, padded |
|---|---:|---:|---:|
| Development, 7,282 words | 6,240 | 6,234 | 6,236 |
| Initial, 6,388 words | 5,046 | 5,069 | 5,050 |
| Remaining, 21,601 words | 16,988 (78.64%) | 17,031 (78.84%) | 16,990 (78.65%) |
| Additional, 321 words | 289 | 290 | 289 |

The [overlapping-window Q8 model](attention/single-native.json) corrected 164 and lost 121 words on the 259 reports. It gained 68 on Kāmil and lost 25 across the three al-Kāfī books. The [padded-window Q8 model](attention/padded-native.json) corrected 116 and lost 114. These are exploratory development results on familiar books. Both models lost development words on the native selection panel. Neither establishes an improvement on an unseen work.

For the two trained checkpoints the largest absolute differences between PyTorch and C++ F32 were 0.0000229 and 0.0000239, respectively. All scored letter decisions agreed in both tests. Moving from native F32 to Q8 changed 11 and 12 letter decisions on the padded precision panel. Exact agreement decreased by one and four words. The decoded results in the table use unpadded inference.

### Replacing the reviser

A separate hosted CPU run inserted both trained candidates into the [existing two-pass decoder](attention/attention-pair.json). The original pilot supplies the positions of marks, so a change that helps the single model can disappear or hurt after combination. All three commands used the same spelling option. We verified combined and sequential outputs on the seven additional reports.

| Exact words | Original pair | Overlapping candidate | Padded candidate |
|---|---:|---:|---:|
| Development, 7,282 words | 6,200 | 6,190 | 6,177 |
| Initial, 6,388 words | 5,680 | 5,668 | 5,668 |
| Remaining, 21,601 words | 19,173 | 19,164 | 19,157 |
| Additional, 321 words | 279 | 280 | 279 |

On 259 reports the overlapping candidate corrected 59 words and lost 68. The padded candidate corrected 52 and lost 68. We retained the original compact pair. These trials used no edition samples. We left the ʿUyūn volumes and al-Ṭūsī control out of the attention comparison. The aggregate reports include the Q8 digests. Both trained candidates remain private research artifacts.

## Joint training and mark placement

We [trained the entire network](../../../experiments/README.md#joint-training-and-mark-placement) to test whether unfreezing the recurrent encoder would help the single-file decoder. Both trials started from the same original Q8 reviser, added two attention blocks and updated all 3,239,951 parameters. They used the same batch order, overlapping windows, word-ending weight and 400,941 screened training words. We kept whole reports together for development and never added the development or reader labels to training.

The [reference run](attention/joint.json) used the original training targets. In the [pilot-guided run](attention/placement.json) the pilot chose which letters to mark. Where both sources supplied a mark, we kept the corpus label. Where only the pilot did, we used its label. This added 27,333 marks and removed 49,061. Evaluation used the original labels throughout. The pilot is only needed during training for this single-file model.

Both trials selected the best of five trained epochs by unpadded single-file development accuracy. The reference run chose epoch four and the guided run chose epoch five. Neither beat the initial checkpoint on development. We still tested their Q8 exports to measure the effect on the other books. The 259 reports have informed model design across experiments and remain development evidence. Neither ʿUyūn nor the al-Ṭūsī control was scored here.

### Native single-file results

| Exact words | Original reviser | [Joint, reference](attention/joint-native.json) | [Joint, pilot placement](attention/placement-native.json) | [Bare row only](attention/bare.json) |
|---|---:|---:|---:|---:|
| Development, 7,282 words | 6,240 | 6,146 | 6,119 | 6,098 |
| Initial, 6,388 words | 5,046 | 5,062 | 5,656 | 5,604 |
| Remaining, 21,601 words | 16,988 | 16,972 | 19,163 | 18,962 |
| Additional, 321 words | 289 | 290 | 283 | 278 |

On the 259 reports the guided model corrected 2,677 words and lost 502 against the original reviser. Its internal readings improved by 2,366 words, while agreement on supplied endings fell by 94 letters. The overall gain of 2,175 words came from Kāmil, which accounts for 18,709 of the 21,601 scored words. On Kāmil it rose from 14,547 to 16,871. Across the three al-Kāfī books it fell from 2,441 to 2,292. The reference run gained six on Kāmil and lost 22 across al-Kāfī.

The two 6,594,592-byte exports use the existing C++ decoder. On the padded precision panel all 27,873 F32 decisions agreed with PyTorch for both models. Maximum absolute differences were 0.0000267 for the reference run and 0.0000229 for the guided run. Quantization changed 22 and 20 decisions respectively, gaining one and six exact words. These precision checks use different windows from the native table.

### Fitting only the bare score

The [small control](attention/bare.json) changed only the 256 coefficients and bias of the bare-letter logit in the original network. It reduced disagreements with the pilot on 1,532,509 training letters from 78,572 to 25,347. The exporter verified all other weights, and the native nonempty label scores were identical on the precision panel. A first comparison mistakenly applied the F32 tolerance to Q8 output and stopped. The repeat separated the two stages. The maximum absolute F32 difference was 0.0000267 with no changed labels. Quantization produced a maximum difference of 0.13736, changing 11 decisions and gaining and losing three words each.

The repeated fit reproduced the Q8 file byte for byte. It kept the original size of 5,452,352 bytes and gained 1,974 exact words, about 91% of the gain from the guided joint model. Kāmil gained 2,097 words while the three al-Kāfī books lost 123. Much of the original gap appears to come from which letters receive marks.

### Replacing the compact reviser

The [reference](attention/joint-pair.json) and [pilot-guided](attention/placement-pair.json) models also ran as the second pass after the original pilot. All three pairs used the existing vowel spelling rules. The combined and sequential commands produced identical text on the additional panel.

| Exact words | Original pair | Joint, reference | Joint, pilot placement |
|---|---:|---:|---:|
| Development | 6,200 | 6,162 | 6,163 |
| Initial | 5,680 | 5,668 | 5,658 |
| Remaining | 19,173 | 19,125 | 19,108 |
| Additional | 279 | 278 | 281 |

We kept the original pair. It scored 88.76% on the 259 reports with no edition samples. The raw guided single-file model scored 88.71%, ten fewer exact words. Ichkil scored 19,483 on these reports. These comparisons do not establish transfer to an unseen work.

### Single file with vowel spelling

The [native spelling comparison](attention/single-spelling.json) ran both single-file models with and without the same existing spelling option. It checked the decoded changes against the reference rules. In single-file mode the final vote and the original prediction always agree, so the change comes from the long vowel rule. This follow-up was motivated by the raw results on these same books.

| Exact words | Original with spelling | Guided with spelling | Original compact pair with spelling |
|---|---:|---:|---:|
| Development | 6,241 | 6,125 | 6,200 |
| Initial | 5,047 | 5,665 | 5,680 |
| Remaining | 16,989 | 19,209 | 19,173 |
| Additional | 289 | 283 | 279 |

On the 259 reports spelling corrected 46 words for the guided model and lost none. With spelling enabled on both single files the guided model fixed 2,688 and lost 468. It reached **19,209/21,601 (88.93%)**, 36 words ahead of the original compact pair. Kāmil contributed 16,916 exact words, 49 more than the pair. Across the three al-Kāfī books it reached 2,293, 13 fewer than the pair. Ichkil led by 274 overall, and exceeding 95% here would require another 1,312 exact words.

The [single-file command](../../../experiments/README.md#joint-training-and-mark-placement) uses only the guided GGUF and the existing C++ executable. These results support testing it as an optional smaller deployment. The losses on development, the initial panel and al-Kāfī relative to the pair argue for keeping the default unchanged until there is independent evidence.

## Mixing placement supervision inside words

The [previous guided model](#joint-training-and-mark-placement) improved internal readings and lost some supplied endings. We kept the same recurrent starting weights, batches, five training epochs, 1.5 weight on word endings and 400,941 screened training words. No reader labels were used to fit these models. We tested three changes.

- [Corpus endings](attention/internal.json) restored the corpus labels at the 11,656 word endings where the pilot's placement disagreed. This left 23,877 added and 40,861 removed marks inside words.
- [Mixed internal labels with corpus endings](attention/mixed.json) kept the same endings and weighted the internal cross entropy 75% toward the guided labels and 25% toward the original corpus.
- [Mixed internal labels with guided endings](attention/mixed-pilot.json) used the same internal mixture but kept the pilot's placement at endings. We added this comparison after seeing the losses from changing the endings.

We chose the best trained epoch by direct single-file development accuracy before applying vowel spelling. In order, the three runs selected epochs five, four and four with 6,072, 6,114 and 6,155 exact words. The corresponding score for full pilot guidance was 6,119. The [native comparison](attention/comparison.json) uses the [existing C++ single-file command](../../../experiments/README.md#mixing-placement-supervision-inside-words) with vowel spelling enabled on every model. Each Q8 file is 6,594,592 bytes.

| Exact words | Full pilot guidance | Corpus endings | Mixed, corpus endings | Mixed, guided endings |
|---|---:|---:|---:|---:|
| Development, 7,282 words | 6,125 | 6,080 | 6,119 | 6,161 |
| Initial, 6,388 words | 5,665 | 5,604 | 5,606 | 5,662 |
| Remaining, 21,601 words | 19,209 | 18,946 | 18,941 | 19,226 |
| Additional, 321 words | 283 | 284 | 283 | 284 |

On the 259 reports the two runs with corpus endings lost 263 and 268 exact words. Errors confined to the last letter rose from 732 to 997 and 1,003 respectively. The third run brought those errors down to 722. It corrected 108 words and lost 91 relative to full guidance. Kāmil gained six and the three al-Kāfī books together gained 11.

The third run improved 47 reports, tied on 172 and regressed on 40. We resampled paired reports 10,000 times within books, preserving each book's report count. The central 95% interval for the exact-word difference was −0.069 to +0.211 percentage points. The small overall advantage is uncertain. These are familiar development books and the intervals say little about new editions.

For the third model, 1,704 of the 2,375 word errors involved only a wrong choice among marks, 518 involved only placement and 153 involved both. Even perfect placement alone with unchanged choices at shared marked letters could fix at most 518 words. Further work needs to improve vowel choice.

All three F32 exports matched PyTorch on all 27,873 scored positions in the padded precision test. The maximum absolute difference was below 0.000025 for each. Q8 changed 13, nine and 21 decisions, for net changes of −2, +3 and zero exact words.

### Repeat training on hosted CPU

We also [repeated the two earlier joint runs](attention/cpu.json) on hosted CPU workers with the same screened files, initialization, seeds and checkpoint selection. The two CPU runs chose epoch three. The original Colab T4 runs selected epochs four and five respectively. The native F32 outputs agreed with all 27,873 reference decisions in both CPU runs.

| Exact words on 259 reports | T4 training | CPU training |
|---|---:|---:|
| Original label targets, single file | 16,972 | 16,935 |
| Pilot-guided placement, single file | 19,163 | 19,204 |
| Original label targets, reviser in compact pair | 19,125 | 19,139 |
| Pilot-guided placement, reviser in compact pair | 19,108 | 19,136 |

The single-file rows use raw decoding. Both compact rows include spelling. Pilot guidance helped substantially in both repeats. The 41-word difference between guided single files is larger than the 17-word gain from mixing internal targets. This comparison varies the training environment and the selected checkpoint, so it cannot isolate a hardware effect.

## Optional fatḥatan on final alif

The single-model spelling rule cannot recover a missed final fatḥatan from a second model's vote. We tested the next best label from the same model on the [pilot-guided file](attention/placement.json). We considered only bare final alif preceded by a bare letter or a letter carrying shadda alone. Forcing fatḥatan whenever it was the strongest nonempty label corrected 36 words on 259 reports but lost 62. One common exception is the silent alif following plural wāw. We therefore also tested excluding all wāw-alif endings. The exclusion saved 61 previously correct words and gave up one correction.

The [optional C++ flag](../../../experiments/README.md#optional-fatḥatan-on-final-alif) applies the exclusion. We replayed native scores through an independent spelling check and compared the full rendered text on all four panels. The [per-book totals](attention/final-alif.json) count changed words among the scored words. Some changes leave a word incorrect.

| Reports | Standard spelling | With the flag | Fixed | Lost |
|---|---:|---:|---:|---:|
| Development | 6,125 | 6,106 | 6 | 25 |
| Initial 66 | 5,665 | 5,675 | 10 | 0 |
| Remaining 259 | 19,209 | 19,243 | 35 | 1 |
| Additional 7 | 283 | 284 | 1 | 0 |

On the 259 reports Kāmil gained 19 words to reach 16,935 and the three al-Kāfī books gained 15 to reach 2,308. Together that is **19,243/21,601 (89.08%)**, 240 fewer correct words than Ichkil. Another 1,278 would be needed to exceed 95%. This is an exploratory result on familiar books. Development lost 19 words, so the flag stays off by default. It requires no additional weights or edition labels.

We repeated the same native test on the [mixed model with guided endings](attention/mixed-alif.json). With standard spelling this model scored 19,226 on the 259 reports. The flag changed 61 words, fixing 24 and losing none. It fixed 13 on Kāmil and 11 on al-Kāfī. It reduced the gain from the rule relative to the original guided model but avoided the loss on development.

| Panel | Mixed, standard spelling | Mixed with the optional flag |
|---|---:|---:|
| Development | 6,161 | 6,162 |
| Initial | 5,662 | 5,669 |
| Remaining | 19,226 | 19,250 |
| Additional | 284 | 284 |

The last comparison gives **19,250/21,601 (89.12%)** on the 259 reports, 77 ahead of the original compact pair. Kāmil reached 16,935/18,709 and al-Kāfī reached 2,315/2,892. The overall gap to Ichkil was 233 words. Exceeding 95% here would require another 1,271. We have no independent edition result for this model.

The hosted C++ build passed the existing dictionary, placement and edition tests. We checked the wrapper against the binary and the old single-file and compact commands against the preceding build on a short smoke input. Both models produced exactly the expected output across the four panels with the flag enabled. The flag is experimental and the compact default is unchanged.

## Choosing among nonempty marks

Two [paired training runs](../../../experiments/README.md#choosing-among-nonempty-marks) added an auxiliary loss for choosing the correct nonempty label at 1,244,870 marked positions in the same 400,941 words. We kept the internal mixture and guided endings. Both objectives use the same initialization and batch order within each pair. The first pair reuses the [previous baseline](attention/mixed-pilot.json). All four runs used Colab T4. Each exports a single 6,594,592-byte Q8 file. We ran the native C++ decoder with standard spelling and the optional final-alif rule.

| Objective and seed | Selected epoch | Development / 7,282 | Initial / 6,388 | Remaining / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|---:|
| Mixed 291231 | 4 | 6,162 | 5,669 | 19,250 | 284 |
| [Conditional 291231](attention/conditional.json) | 4 | 6,171 | 5,671 | 19,264 | 286 |
| [Mixed 291235](attention/mixed-repeat.json) | 4 | 6,159 | 5,671 | 19,250 | 286 |
| [Conditional 291235](attention/conditional-repeat.json) | 3 | 6,153 | 5,678 | 19,275 | 287 |

On the 259 reports the [first comparison](attention/conditional-native.json) corrected 50 words and lost 36. The [second](attention/repeat-native.json) corrected 98 and lost 73. Resampling paired reports 10,000 times within books gave central 95% intervals of −0.014 to +0.152 and −0.028 to +0.256 percentage points. Both include zero. Development improved for one seed and declined for the other. The second conditional model scored 16,945/18,709 on Kāmil and 2,330/2,892 on al-Kāfī.

We also held the mixed model's rendered positions fixed and inserted the conditional model's highest scoring nonempty label at each marked letter. The respective gains were 13 and 22 words. This diagnostic uses two models. The following counts on the same reports show how much a perfect selector with access to the reference could recover at those fixed positions.

| Allowed nonempty labels | Seed 291231 | Seed 291235 |
|---|---:|---:|
| First choice only | 19,263 | 19,272 |
| Second choice at most once per word | 20,307 | 20,310 |
| First two at every letter | 20,512 | 20,514 |
| First three at every letter | 20,821 | 20,818 |
| Any label with the same placement | 20,959 | 20,953 |

Exceeding 95% requires 20,521 exact words here. Even perfect selection between the top two labels with these masks misses that threshold. The top-three counts assume every ambiguity can be resolved correctly. The remaining 642 and 648 words have incompatible placement. This suggests testing richer candidate readings together with changes to placement.

The three new native F32 exports each reproduced all 27,873 padded development decisions, with maximum absolute score differences below 0.000027. Quantization changed 17 decisions for the first conditional run, 12 for the repeated mixed run and nine for the repeated conditional run. Exact words changed by +3, +1 and −2 respectively. The table uses unpadded Q8 predictions. No ʿUyūn or al-Ṭūsī evaluation was used.

## CPU spelling and checkpoint averaging

We ran the same [spelling check](attention/cpu-alif.json) on the [CPU-trained guided model](attention/cpu.json). On 259 reports, raw decoding got 19,204 words right. Standard vowel spelling raised that to 19,237. The guarded final-alif option changed 80 words, corrected 38 and lost none. Skipping the wāw guard would have lost 58. On development the guarded option corrected nine and lost 13.

The [average](attention/average.json) uses the CPU placement model and both T4 models initialized with seed 291231. We [averaged dequantized weights](../../../experiments/README.md#cpu-spelling-and-checkpoint-averaging) with equal weights and exported the result to one Q8. Its C++ F32 export matched all 27,873 decisions with a maximum absolute error of 0.0000229. Quantization changed 18 decisions and lost two exact words in the padded check.

| Single Q8 with both spelling options | Development | Initial | Remaining | Additional |
|---|---:|---:|---:|---:|
| Original mixed | 6,162 | 5,669 | 19,250 | 284 |
| CPU placement | 6,119 | 5,678 | 19,275 | 284 |
| Average | 6,127 | 5,676 | 19,273 | 286 |

On the 259 reports the [paired comparison](attention/averaged.json) found 122 corrections and 97 losses for CPU placement relative to the original mixed file. The 95% interval was −0.020 to +0.264 percentage points. Averaging then corrected 84 and lost 86 relative to CPU placement. Its interval was −0.131 to +0.119 points. The CPU model and second conditional run tied at **19,275/21,601 (89.23%)**. CPU placement reached 16,955 on Kāmil and 2,320 across al-Kāfī. The conditional model did ten words better on al-Kāfī and ten worse on Kāmil.

Both are 208 words behind Ichkil's 19,483 and 1,246 short of exceeding 95% on this panel. These are exploratory results on familiar books without edition calibration. There is no independent edition result for either candidate. The existing default is unchanged.

## Contextual ranking with one Q8 model

The [native ranker](../../../experiments/README.md#contextual-ranking-with-one-q8-model) scores the three strongest nonempty labels and allows adding or removing marks. Its seven-position window contains characters and model probabilities, including adjacent words where they fit. It uses 38,511 learned parameters in a separate text file. The base is the conditional model with seed 291235. All decoded comparisons include the same long-vowel and final-alif spelling rules.

### Training without in-sample predictions

The [two folds](attention/context-folds.json) contain 317,726 scored words. A new proxy network learned from 350,058 screened Hadith API words. One copy then trained on 119,074 al-Kāfī words and predicted al-Ṭūsī. Another trained on 192,827 al-Ṭūsī words and predicted al-Kāfī. We cut overlapping normalized eight-word spans before training each proxy. Only the proxy predictions supply training features. The full standalone model supplies the scores at inference, so its errors and score distribution can differ. This is a test of transfer from smaller taggers.

We retained the [screened source inventory](spans/sources.json). The newer [CrispFolio index](https://github.com/CrispStrobe/CrispFolio/blob/eb5b1193764dfdaa9376c8ff347b716aa3276281/tool/arabic_vocalized_index.json) adds six Tashkeela entries and a Wikisource grammar text since [the earlier index](https://github.com/CrispStrobe/CrispFolio/blob/f7ed2926badc1fbe7b70e11ac84c5445875bbb77/tool/arabic_vocalized_index.json). We kept these separate to hold the training sources constant. No ʿUyūn or al-Ṭūsī control results entered selection.

The [first fit](attention/context.json) targeted the original corpus marks. We chose the strengths of the choice and placement corrections by exact words on 86 development reports, testing 0, 0.25, 0.5 and 1 for each. The strongest development setting used 0.5 for choice and zero for placement. It gained six development words but lost six on the 259 reports. At half strength for both corrections, the model lost 2,838 words there. The placement-only replay lost 2,837.

### Why placement failed

The [letter audit](attention/context-audit.json) counts switches between bare and marked before the final spelling rules. In the al-Kāfī fold the placement correction removed 24,480 marks and added 383. In the al-Ṭūsī fold it added 6,046 and removed 275. The two works favor different pointing conventions. A correction learned from one work's errors on the other can reverse a correct decision on a third set of reports.

On the 259 reports the correction changed 4,477 positions including 3,582 alifs. Of these 4,477 changes, 310 restored the exact label and 4,149 lost a correct one. A [follow-up fit](attention/context-guided.json) applied the pilot's placement policy to the training targets, adding 22,277 marks and removing 47,051. We kept both proxy score streams unchanged. The [second audit](attention/context-guided-audit.json) recorded 346 switches, including 94 alifs, with 102 corrections and 231 losses. The remaining switches changed one wrong prediction into another. The development selection again disabled placement correction.

### Complete words after spelling

| Model | Development / 7,282 | Initial / 6,388 | Remaining / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Conditional Q8 alone | 6,153 | 5,678 | 19,275 | 287 |
| [Original targets, selected](attention/context-native.json) | 6,159 | 5,670 | 19,269 | 287 |
| Original targets, both adjustments at 0.5 | 5,286 | 4,753 | 16,437 | 260 |
| [Guided targets, selected](attention/context-guided-native.json) | 6,165 | 5,670 | 19,273 | 288 |
| Guided targets, both adjustments at 0.5 | 5,929 | 5,638 | 19,190 | 278 |

On the 259 reports the first selected scorer corrected 77 words and lost 83. The guided scorer corrected 92 and lost 94, gaining one word on al-Kāfī and losing three on Kāmil. Resampling paired reports 10,000 times within books gave central 95% intervals of −0.150 to +0.089 and −0.128 to +0.100 percentage points respectively. These experiments used familiar panels and the second fit followed inspection of the first. Neither selected scorer demonstrated an improvement. The standalone Q8 remains preferable, with no sidecar or extra computation.

We ran the native C++ executable for the selected setting and the joint setting in each fit. Both matched the independent scoring and spelling implementation on every rendered line across all four panels. The maximum absolute differences between C++ and PyTorch adjustments across 139,702 input letters per fit were below 0.000008 and 0.000005 respectively. The placement-only and choice-only comparisons used score replay. Checks also covered the third-ranked label, adding and removing marks, invalid weights, the wrapper, empty and long inputs and the previous single-file flags. The two selected files add 496,747 and 492,798 bytes respectively. The experimental flag remains opt-in.

## Arabic domain adaptation

A single 7,496,704-byte Q8 file reached **19,916 exact words out of 21,601 (92.20%)** on the familiar 259 reports. It runs in C++ without a teacher, selector or second network. It derives from [Ichkil 0.3.0](https://huggingface.co/ichkil/ichkil) by Maaouia BenHamed. The smaller CrispNLP architecture is a separate experiment below. See the [recipe and MIT attribution](../../../experiments/README.md#adapting-ichkil-for-one-file-arabic-inference).

### Separate model gains from spelling

All comparisons use [the same pinned Q8 source](https://huggingface.co/cstr/ichkil-GGUF/tree/e34a516ccb4105939ac611bb1b665117f8563358) and [CrispEmbed runtime](https://github.com/CrispStrobe/CrispEmbed/tree/544610f9f9f9fc82b0494baaa5ace335f9ac445e). The replay scored 19,482 raw words, one fewer than the earlier 19,483. The cause is unresolved. We kept the replay baseline for every paired comparison. The raw C++ CLI output matched the direct runtime on every line of the four panels. An independent spelling implementation checked each styled line.

| Q8 model | Raw exact | Same reader spelling | Change vs styled Ichkil | Paired 95% interval in percentage points |
|---|---:|---:|---:|---:|
| [Ichkil](adaptation/spelling.json) | 19,482 | 19,782 | 0 | — |
| [Classifier only](adaptation/head-native.json) | 19,510 | 19,783 | +1 | −0.09 to +0.10 |
| [Full adaptation](adaptation/full-native.json) | 19,636 | 19,916 | +134 | +0.43 to +0.83 |

The spelling option removes redundant sukūn on long vowels under the previous rules. It moves existing fatḥatan to a final bare alif and keeps shadda on the preceding consonant. Applying it to Ichkil alone fixed 324 words and lost 24. With both models raw, adaptation gained 154 words (+0.71 points, interval +0.52 to +0.92). With both styled, it corrected 267 words and lost 133. Of 259 reports, 101 improved, 34 declined and 124 tied. The gain split into 117 in *Kāmil al-ziyārāt* and 17 across the three *al-Kāfī* books. Moving from raw Ichkil to the styled adaptation gained 434 words, including the spelling effect.

Intervals use 10,000 paired resamples of whole reports within each book. They measure variation within the panel. Repeated development use and possible exposure in upstream training limit generalization. Of 1,685 remaining errors, 1,097 involved only mark choice, 495 only placement and 93 both. Exceeding 95% on this panel would require another 605 correct words. A general claim requires fresh, independently reviewed data.

| Panel | Words | Raw Ichkil | Raw adaptation | Styled Ichkil | Styled adaptation |
|---|---:|---:|---:|---:|---:|
| Initial 66 reports | 6,388 | 5,745 | 5,796 | 5,814 | 5,866 |
| Main 259 reports | 21,601 | 19,482 | 19,636 | 19,782 | 19,916 |
| Checkpoint selection | 7,282 | 6,047 | 6,151 | 6,172 | 6,273 |
| Seven additional reports | 321 | 272 | 277 | 278 | 283 |

### Training and export

We trained the [classifier](adaptation/head.json) and [full model](adaptation/full.json) on the same 400,941 scored words in the pilot and related portions of the [screened inventory](spans/sources.json). Training split at spaces up to 192 characters per segment. The frozen original supplied mark placement and a distribution over labels at temperature two. We used the supplied reading where both sources marked the letter. The loss added twice the divergence from the teacher and weighted word endings by 1.5. We selected the best trained checkpoint by raw development exact words. The full model improved from 6,049 to 6,151 before quantization at epoch three. On the 265-position implementation check the maximum absolute difference from native F32 stayed below 0.00002 before and after the full fit, including packed batches. All panel scores above use decoded Q8 text.

The [distilled student](adaptation/student.json) started from the 3,239,951-parameter conditional CrispNLP model. We combined the two bare teacher classes and matched the other labels by mark string. Every trained epoch lost development accuracy. With the same 15-label decoder, vowel spelling and final tanwin on both sides, the [Q8 comparison](adaptation/student-native.json) fell from 19,275 to 18,859 words. The padded native F32 export changed zero of 27,873 decisions and Q8 changed eight. The training regression was already present before export. We retained the original independent model.

### Transfer to two protected volumes

After freezing the checkpoints and spelling rules, we sampled one eighth of each [original test volume](#held-out-volumes) of *ʿUyūn aḫbār al-Riḍā*, rounding up to 44 and 76 reports. The [paired sample](adaptation/transfer.json) uses seed 291249 and uniform sampling without replacement within volume. These passages were protected during local training. We cannot rule out upstream exposure. This is one existing benchmark work, with no new linguistic review. No control passages entered the test or training.

| Volume | Scored words | Raw Ichkil | Raw adaptation | Styled Ichkil | Styled adaptation |
|---|---:|---:|---:|---:|---:|
| 1 | 7,198 | 4,290 | 4,295 | 4,370 | 4,369 |
| 2 | 9,019 | 6,155 | 6,185 | 6,292 | 6,322 |
| Total | 16,217 | 10,445 | 10,480 | 10,662 | 10,691 |

The styled adaptation scored 65.92% against 65.75% for styled Ichkil. Its 143 corrections and 114 losses gave a gain of 0.18 points (paired 95% interval −0.07 to +0.40). The raw gain of 35 words was also uncertain (−0.03 to +0.43 points). Comparing the styled adaptation with raw Ichkil gives +246 words (+1.04 to +2.04 points), largely explained by spelling. The matched comparison does **not** establish a clear transfer gain.

Among the 5,526 styled adaptation errors, 3,575 involved only missing or extra marks, 1,479 only wrong choices on marked letters and 472 both. Editorial differences or missing annotations can affect exact agreement. The counts alone cannot determine which readings are linguistically wrong. We kept both volumes out of checkpoint selection and left defaults unchanged.

### Complete protected volumes

The [complete comparison](adaptation/complete.json) used the same two frozen files, runtime revision and spelling rules. We reran all 954 reports. Every aggregate from the earlier sample reproduced exactly, including its paired intervals. The other 834 reports contributed 129,989 additional scored words. We kept both volumes out of model selection.

| Reports | Words | Raw Ichkil | Raw adaptation | Styled Ichkil | Styled adaptation | Matched change, 95% interval in points |
|---|---:|---:|---:|---:|---:|---:|
| Original 120 | 16,217 | 10,445 | 10,480 | 10,662 | 10,691 | +0.179 (−0.071 to +0.401) |
| Remaining 834 | 129,989 | 83,349 | 83,528 | 85,211 | 85,280 | +0.053 (−0.021 to +0.127) |
| All 954 | 146,206 | 93,794 | 94,008 | 95,873 | 95,971 | +0.067 (−0.002 to +0.138) |

The raw adaptation improved 64.15% to 64.30% (+214 words, paired interval +0.079 to +0.214 points). The raw gain on the 834 additional reports was 179 words (+0.067 to +0.209 points). Applying the same spelling rules to both systems narrowed the full-volume difference to **65.57% versus 65.64%**. The matched adaptation corrected 1,134 words and lost 1,036. It lost 11 words in volume one and gained 109 in volume two. Across reports, 208 improved, 196 declined and 550 tied.

The gain of 98 words is uncertain under the matched comparison. Errors involving only mark choice fell from 13,052 to 12,767 and mixed errors fell from 4,509 to 4,438. Errors involving only placement rose from 32,772 to 33,030. The report-level intervals describe these two volumes of a single work. They do not measure variation across authors or independently reviewed editions.

## Distilling vowel choices

We started each fit from the [conditional Q8 model](attention/conditional-repeat.json), seed 291235. It has 3,239,951 parameters and uses a 15-label head. The [training code](../../../experiments/README.md#distilling-vowel-choices) used the original F32 Ichkil as a teacher only while building targets. The student retains its own architecture, vocabulary, mark placement probabilities in the training targets and 128-character inference windows. Each model needs one 6,594,592-byte file at inference.

| Training run | Scored words | Shared marked positions | Targets with changed top label | Epochs |
|---|---:|---:|---:|---:|
| [Pilot and related](adaptation/domain.json) | 400,941 | 1,217,350 | 30,014 | 4 |
| [Also seven Hadith API collections](adaptation/wide.json) | 2,266,466 | 6,954,707 | 99,856 | 2 |

The [source inventory](spans/sources.json) and split checks are unchanged. On the shared marked positions the target divided probability among the fourteen vowel labels using Ichkil and any supplied mark. The largest absolute change in the probability of no mark was zero in both sets of targets. The largest error in total probability was below 0.0000005. Training weighted word endings by 1.5. The wider run used fewer epochs but processed more words overall, so this comparison cannot isolate the effect of data volume alone.

We evaluated the trained files under two conditions. The direct result uses the C++ single-file command with vowel spelling and final tanwin. The diagnostic freezes the starting decoder’s rendered mark positions and fills them with the student's highest-scoring nonempty labels. This second calculation uses both networks. Target probabilities alone cannot guarantee identical mark positions after fitting and quantization.

### Native student results

The raw starting checkpoint scored 6,154/7,282. The best trained epochs scored 6,119 for the domain fit (epoch four) and 6,201 for the wider fit (epoch one). A separate [selection sweep](adaptation/blend.json) loaded the Q8 files, dequantized them and scored the original, both endpoints and eight intermediate blends on that same development split. The wider endpoint won with 6,201 exact words. No interpolated file was selected.

The [native comparisons](adaptation/choices.json) use the deployed spelling and final-alif vote. These numbers include the effect of output spelling. The 259 reports have been inspected in earlier experiments.

| Q8 decoder | Development / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Original conditional | 6,153 | 5,678 | 19,275 | 287 |
| Domain | 6,122 | 5,644 | 19,109 | 279 |
| Domain with original positions | 6,142 | 5,649 | 19,100 | 279 |
| Wider | 6,204 | 5,650 | 19,212 | 284 |
| Wider with original positions | 6,176 | 5,657 | 19,225 | 284 |

The wider Q8 gained 51 words on development but lost 63 on the main panel (377 corrected, 440 lost, paired 95% interval −0.61 to +0.01 points). Of that deficit, 60 words came from *Kāmil*. Forcing the original positions still left the wider student 50 words behind. Even perfect selection among its two highest nonempty scores per marked letter at these positions could recover at most 20,500 words. The threshold for 95% is 20,521. The three highest scores cover 20,796 words, assuming perfect choices.

In the [direct comparison against Ichkil](adaptation/teacher.json), both files used the same native restorer and reader spelling. This path omits the extra final-alif vote. The wider student scored 6,215 against Ichkil’s 6,172 on development and **19,202 against 19,782** on the main panel. The paired interval for the main difference was −3.21 to −2.09 points. The wider student corrected 458 words and lost 1,038. The original independent checkpoint remains preferable on the main panel.

For both trained students, native F32 export matched all 27,873 decisions on the padded check, with maximum absolute score error below 0.000013. Q8 changed 20 decisions in the domain fit (+2 exact words) and 17 in the wider fit (−2 exact words). This checks the export separately from the unpadded C++ scores above. Both trained files remain private research artifacts.

## Ranking complete readings from three vowel choices

We added an optional [C++ whole-word decoder](../../../experiments/README.md#ranking-complete-readings-from-three-vowel-choices) to the independent conditional Q8 checkpoint. The neural network and its spelling rules are unchanged. Where the model supplies a mark, we consider the three highest nonempty scores. We keep the 12 best sequences by cumulative score gap as we extend the word. We freeze bare positions and spelling edits. This lets a word receive a reading absent from the training inventory.

The ranker uses five neural and edit features plus presence and log count for each of 22 contexts. It looks up evidence for internal readings, complete words and endings using the neighboring unpointed words. Training on the [screened 2,266,466 words](spans/sources.json) retained 1,821,635 count entries with at least three observations. The 49 coefficients were fitted on development words with a reachable reference and more than one candidate. We minimized conditional cross-entropy with an L2 penalty toward the neural score alone. All scored words remain in the evaluation denominator.

### Independent model

The [independent ranker](attention/beam.json) used five folds of the 86 development reports assigned by report index modulo five. We tested how far to move from the original scores toward the fitted coefficients. Across the held-out folds, strengths 0, 0.25, 0.5, 0.75 and 1 gave 6,153, 6,176, 6,194, 6,206 and 6,215 exact words. We refitted at full strength on all development reports. The first row below includes this refit.

| Panel | Scored words | Conditional Q8 | Ranked | Reference in beam | Corrected | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Development | 7,282 | 6,153 | 6,226 | 6,779 | 129 | 56 |
| Initial 66 reports | 6,388 | 5,678 | 5,682 | 6,122 | 62 | 58 |
| Main 259 reports | 21,601 | 19,275 | 19,336 | 20,749 | 262 | 201 |
| Additional 7 reports | 321 | 287 | 286 | 299 | 1 | 2 |

On the main panel, word accuracy rose from 89.23% to **89.51%**. The paired 95% interval was +0.063 to +0.494 percentage points across 10,000 resamples of reports within books. Of 259 reports, 80 improved, 58 declined and 121 tied. The gain split into 45 words in *Kāmil* and 16 across the *al-Kāfī* books. Internal readings gained 80 exact words, while correct supplied endings fell by 17. The smaller panels gave uncertain results. These are familiar works and the comparison cannot establish performance on unseen editions.

A perfect choice among the proposed readings could recover 20,749 words. That would clear 95% on this panel. The current ranker still needs 1,185 more correct words to reach 20,521. The 852 missing reference readings cannot be recovered by score changes alone.

The hosted test reproduced the original decoder line by line, independently enumerated the candidate labels and score gaps, and checked all final native predictions against score replay. A second hosted fit reproduced every aggregate. Packing the count table and coefficients reduced their combined size from 41,255,648 to 13,072,281 bytes. We verified every key, count and coefficient against the text representation. The independent model also requires its 6,594,592-byte GGUF. The optional ranker adds storage and work at inference, and the original single-file command remains available.

### Ranking the adapted reader

We repeated the fit on the [full adaptation](adaptation/full.json) using a [separate ranker](adaptation/beam.json). The original reader uses 16 output labels, two of which represent no mark. We took the higher bare score and mapped the remaining labels by mark string. For normalized reports we split at the last available space within the reader window. The projected scores with reader spelling reproduced the existing native reader output on every line before ranking. When the spelling policy moved fatḥatan to the final alif, the ranker left that edit alone.

The five development folds gave 6,273, 6,281, 6,286, 6,296 and 6,298 exact words across the same strength grid. Full strength won. The first row uses the final fit on the entire development panel.

| Panel | Scored words | Adapted reader | Ranked | Reference in beam | Corrected | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Development | 7,282 | 6,273 | 6,309 | 6,618 | 66 | 30 |
| Initial 66 reports | 6,388 | 5,866 | 5,868 | 6,186 | 32 | 30 |
| Main 259 reports | 21,601 | 19,916 | 19,921 | 20,898 | 125 | 120 |
| Additional 7 reports | 321 | 283 | 281 | 292 | 1 | 3 |

The main result rose from 92.20% to 92.22%. The paired 95% interval for the five-word gain ranged from −0.140 to +0.187 percentage points. The ranker adds 13,072,340 bytes for this model. The evidence gives little reason to pay that cost on the adapted reader. The original Ichkil with matched spelling scored 19,782/21,601 in the [earlier comparison](#separate-model-gains-from-spelling). The interval here measures the added ranker alone. Neither ranking experiment used the two protected volumes or the al-Ṭūsī control.

## Smaller tables and separate edit costs

The [independent model](attention/penalties.json) gained 13 exact words on the 259 reports when the ranker became more conservative about endings. It gained 20 correct supplied endings and lost five exact internal readings. The interval for the whole-word change includes zero. The [adapted reader](adaptation/penalties.json) selected a cost on internal changes instead, with no net gain on that panel.

We fixed two minimum counts before fitting. The original table retains 1,821,635 keys observed at least three times. Keeping only those observed at least 12 times leaves 335,987 keys. Both tables use the same screened training counts and preserve candidate order, spelling and bare positions. We fitted the same 49 coefficients for each table on four of five development folds and counted exact words on the remaining fold. Each report belongs to one fold. Every scored word counts, including those without a reachable reference.

We subtracted a cost for each changed internal letter and a separate cost for changing the last letter. The values in search order were 0, 0.25, −0.25, 0.5, −0.5, 1, −1, 2 and 4. We took the first maximum over all 81 pairs in row order, with the internal cost indexing rows. The shared cost comparison uses the diagonal. After selecting costs we refitted coefficients on all 86 development reports. The following selection counts are out of 7,282 words and include the benefit of searching that grid.

| Model | Minimum count | No cost | Best shared cost | Shared exact | Internal cost | Final cost | Separate exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent | 3 | 6,215 | 0 | 6,215 | 0 | 1 | 6,219 |
| Independent | 12 | 6,188 | 0 | 6,188 | 0 | 1 | 6,198 |
| Adapted | 3 | 6,298 | 0.5 | 6,302 | 1 | 0 | 6,308 |
| Adapted | 12 | 6,288 | 0.5 | 6,294 | 0.25 | 0.5 | 6,295 |

### Decoded results

Each interval compares the indicated native decoder with the previous full ranker for that model. We resampled whole reports within books 10,000 times. All four selected files reproduced every line of the independent score replay. Neither the 259 reports nor the other comparison panels entered cost selection. The two protected volumes and al-Ṭūsī control remained outside this comparison.

| Model and ranker | Development refit / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 | Main change, 95% interval in percentage points |
|---|---:|---:|---:|---:|---:|
| Independent, previous | 6,226 | 5,682 | 19,336 | 286 | Reference |
| Independent, full | 6,223 | 5,681 | 19,349 | 286 | −0.065 to +0.187 |
| Independent, smaller | 6,201 | 5,672 | 19,307 | 287 | −0.316 to +0.062 |
| Adapted, previous | 6,309 | 5,868 | 19,921 | 281 | Reference |
| Adapted, full | 6,313 | 5,867 | 19,921 | 280 | −0.099 to +0.087 |
| Adapted, smaller | 6,295 | 5,869 | 19,915 | 284 | −0.157 to +0.099 |

The independent full table corrected 88 words and lost 75. Across the 259 reports, 42 improved, 38 declined and 179 tied. The adapted full table corrected 43 and lost 43. Pruning alone, with refitted weights and zero extra cost, yielded 19,306 independent and 19,901 adapted exact words. Separate costs recovered one and fourteen words respectively. This leaves the smaller adapted ranker one word behind the adapted GGUF alone.

### Linux CPU measurements

The [independent](attention/beam-speed.json) and [adapted](adaptation/beam-speed.json) runs used the same first eight main reports, 431 input words and 1,499 letters. Each configuration ran once to warm the file cache and three times in fresh processes, reversing the order on the second repeat. Times include loading and decoding. The table gives the median wall time and maximum Linux `wait4` peak RSS across the three measured runs. The full-size timing uses the previous ranker, whose file size and scoring operations match the tuned full table. Treat the two workers separately. The process peak can include memory inherited from the launcher, so equal peaks do not prove equal decoder allocations.

| Model | Files | Combined bytes | Seconds | Peak KiB |
|---|---|---:|---:|---:|
| Independent | GGUF | 6,594,592 | 0.8995 | 25,092 |
| Independent | GGUF and previous ranker | 19,666,873 | 1.0738 | 33,060 |
| Independent | GGUF and smaller ranker | 9,267,337 | 0.9467 | 25,092 |
| Adapted | GGUF | 7,496,704 | 1.0408 | 38,832 |
| Adapted | GGUF and previous ranker | 20,569,044 | 1.1859 | 53,528 |
| Adapted | GGUF and smaller ranker | 10,169,508 | 1.0833 | 41,632 |

The smaller independent ranker saves 10,399,536 bytes, or 79.6% of the auxiliary file. It gives up 29 exact words against the previous ranker. The single-file adapted reader retains the stronger size and accuracy tradeoff on these reports. Both rankers remain optional. See the [reproduction commands](../../../experiments/README.md#pruning-the-word-table-and-tuning-edit-costs).

### Where the remaining errors occur

The independent model's 13-word gain over its previous full ranker splits into +25 on *Kāmil* and −12 across the *al-Kāfī* books. The same cost need not transfer to a new work. The table below counts the remaining misses of the full models on the 259 reports. It combines the recorded candidate coverage with the errors by book. A placement mismatch means that at least one letter differs in whether it carries a mark, even if other letters also have wrong marks. The ranker freezes those positions.

| Model | Wrong choice with reference available | Reference absent, positions agree | Positions differ | Total missed | Net correct words needed for 95% |
|---|---:|---:|---:|---:|---:|
| Independent | 1,400 | 208 | 644 | 2,252 | 1,172 |
| Adapted | 977 | 115 | 588 | 1,680 | 600 |

For the independent model, 20,749 references occur among the candidates and 19,349 were selected. Of the 852 missing references, 494 have placement errors alone and 150 mix placement and mark choice. The remaining 208 match the placement mask but fall outside the proposals. With this fixed inventory the independent ranker must recover at least 1,172 of 1,400 reachable mistakes without losing correct words to clear 95% here. This calculation describes a ceiling on familiar reports. A claim of generalization still requires reviewed works held outside development.

### Direct comparison with Ichkil

A [separate native run](beam-reference.json) rebuilt the executable against [CrispEmbed 544610f](https://github.com/CrispStrobe/CrispEmbed/tree/544610f9f9f9fc82b0494baaa5ace335f9ac445e) and decoded the same normalized inputs with the original [Ichkil Q8](https://huggingface.co/cstr/ichkil-GGUF/tree/e34a516ccb4105939ac611bb1b665117f8563358), both single-file models and both full tables. The adapted model uses Ichkil-derived weights and shares the original reader spelling policy. The independent model uses its own spelling rules, so its comparison with Ichkil measures the deployed systems together with their spelling differences. The following comparisons use the same 21,601 scored words in 259 reports.

| Full table | Reference | Exact versus reference | Corrected | Lost | Reports better / worse / tied | Paired 95% change in percentage points |
|---|---|---:|---:|---:|---:|---:|
| Independent | Independent GGUF | 19,349 vs 19,275 | 194 | 120 | 75 / 38 / 146 | +0.165 to +0.514 |
| Independent | Original Ichkil | 19,349 vs 19,782 | 562 | 995 | 64 / 134 / 61 | −2.544 to −1.409 |
| Adapted | Adapted GGUF | 19,921 vs 19,916 | 86 | 81 | 44 / 39 / 176 | −0.130 to +0.165 |
| Adapted | Original Ichkil | 19,921 vs 19,782 | 306 | 167 | 103 / 41 / 115 | +0.427 to +0.880 |

The independent model reached **89.57%** against **91.58%** for original Ichkil. Of its 433-word deficit, 398 came from *Kāmil*. The adapted model reached **92.22%**, with 122 of its 139 additional exact words coming from *Kāmil*. On the initial 66 reports the adapted model gained 53 words over Ichkil and the independent model lost 133. The extra seven reports contain only 321 scored words.

The adapted advantage on these familiar reports comes largely from the single-file adaptation. The added ranker contributes five words with an interval spanning zero. The [earlier protected comparison](#complete-protected-volumes) tested only the frozen adaptation and found an uncertain advantage under matched spelling. These results establish neither a general win across editions nor 95% accuracy.

## Learning context for competing readings

We trained a [context model](context-training.json) to distinguish readings with the same unpointed word and the same marked positions. We grouped the [2,266,466 screened words](spans/sources.json) by spelling and mark positions. Each group retained up to eight readings seen at least three times. The 7,560 groups with two or more retained readings supplied 1,429,086 training examples. The network received no Q8 predictions or teacher scores.

Each of the two words to the left and two to the right supplies a full spelling, a two-letter prefix and suffix, and a one-letter suffix. We sum their hashed embeddings per neighbor, concatenate the four vectors and project to 24 values with a hyperbolic tangent. Each candidate gets a vector from the complete spelling and marks, the same pair without the final mark, the mark sequence alone and the final tag. Its dot product with the context vector adjusts the log frequency of that reading during training. Hash collisions can share parameters between unrelated features.

The network trained for four epochs on all eligible examples and two more on the 214,227 from the pilot and related works, restarting from the best first-stage checkpoint. For checkpoint selection we gave it the reference mark positions and limited the task to the 3,529 development words whose reference occurred in a retained group. Choosing the most frequent reading gave 2,299 correct. The four training epochs gave 3,196, 3,173, 3,215 and 3,226. The final two gave 3,229 and 3,215. This restricted task measures disambiguation with known placement. It cannot establish end-to-end accuracy.

The [C++ scorer](../../../experiments/README.md#learning-context-for-competing-readings) uses the network's score difference relative to the original Q8 reading. The prior ranker already includes frequencies. The new term only applies where both readings occur in the full training count table. It leaves unsupported candidates' scores alone and never changes the proposed readings. It uses the original selected edit costs and adds 2,368,620 bytes to the full ranker, including the strength field.

To choose the strength we refitted the original 49 coefficients on four development folds at a time and scored the fifth. We tried 0, 0.125, 0.25, 0.5, 0.75, 1, 1.5 and 2, picking the smallest maximizer. The context checkpoint and edit costs had already seen development labels. These folds support selection only. If zero wins, the evaluator tests 0.5 as a separate diagnostic. Neither protected volume nor the al-Ṭūsī control entered this experiment.

### Context scores and decoded words

For the [independent model](attention/beam-context.json) the development folds gave 6,219, 6,225, 6,223, 6,225, 6,223, 6,210, 6,192 and 6,185 exact words. The tie selected 0.125. For the [adapted reader](adaptation/beam-context.json) the counts were 6,308, 6,308, 6,308, 6,300, 6,287, 6,269, 6,239 and 6,222. The tie selected zero. The adapted diagnostic below uses 0.5. We retain the previous adapted model.

| Model | Development refit / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Independent, previous full | 6,223 | 5,681 | 19,349 | 286 |
| Independent, context 0.125 | 6,224 | 5,680 | 19,359 | 286 |
| Adapted, previous full | 6,313 | 5,867 | 19,921 | 280 |
| Adapted, diagnostic 0.5 | 6,307 | 5,867 | 19,906 | 280 |

On the 259 reports the independent result rose from 89.57% to **89.62%**. The scorer changed 43 words, correcting 19 and losing nine. Fourteen reports improved, six declined and 239 tied. The paired 95% change from 10,000 resamples within books was 0.000 to +0.093 percentage points. All ten net gains came from *Kāmil*. Internal readings gained six exact words and supplied endings gained four. The adapted diagnostic corrected 67 words and lost 82. Its interval was −0.174 to +0.039 percentage points.

Original Ichkil with reader spelling scored 19,782. Against that reference the independent model corrected 564 words and lost 987, a deficit of 423 words with a paired 95% change of −2.503 to −1.363 percentage points. The two systems use different spelling rules. The independent model needs another 1,162 exact words for 95% on these familiar reports. This result gives little evidence of a benefit on a new work.

On the main inputs, 11,774 independent and 11,216 adapted word positions had at least one supported alternative to the original Q8 reading. These counts include unscored input words. We reconstructed support from the training strings and compared the native score differences against PyTorch. The largest absolute discrepancy across all panels was below 0.000005. Native output matched the complete score replay on every report. Hosted tests also exercised missing neighbors, rare readings, nonfinite weights, malformed model files and compatibility with the earlier format. The context ranker remains optional.

### Limits of the context correction

The [independent audit](attention/beam-context-audit.json) and [adapted audit](adaptation/beam-context-audit.json) start from the previous full rankers on the same 21,601 words. Each missed word appears once, at the first applicable obstacle. A supported reading occurred at least three times in the training table. The Q8 anchor is the spelling-adjusted neural output before ranking.

| Obstacle or opportunity | Independent | Adapted |
|---|---:|---:|
| Mark positions differ | 644 | 588 |
| Spelling freezes a needed edit at matching positions | 0 | 0 |
| Needed mark falls outside the three choices | 135 | 67 |
| Reference sequence falls outside the 12 retained readings | 73 | 48 |
| Reference proposed, Q8 anchor unsupported | 704 | 453 |
| Reference proposed, another fixed score beats it | 129 | 89 |
| Learned correction cannot improve the reference relative to the winner | 267 | 230 |
| Correction favors the reference over the winner, but no grid value selects it | 101 | 58 |
| At least one grid value selects the reference | 199 | 147 |
| **Previous full ranker errors** | **2,252** | **1,680** |

The first four rows account for 852 independent references outside the beam. The remaining 1,400 are present. On 704 of these the unsupported anchor switches the entire correction off. On another 129 the correct reading has a fixed score and trails another fixed score, including ties lost by candidate order. The anchor and unsupported alternatives keep fixed scores. Even allowing arbitrary scores for every eligible alternative leaves at most 567 recoverable mistakes. Keeping all earlier correct words gives an upper bound of **19,916/21,601 (92.20%)**. The analogous bound for the adapted ranker is **20,356/21,601 (94.24%)**. Both bounds assume the previous coefficients, spelling and proposals stay fixed.

With this trained network, even choosing a different grid value per word with access to the answer could recover only 199 independent errors. The selected global value recovered 19 and introduced nine. The audit never chose a new weight on these reports. Reaching 95% will require other changes. One candidate is to train a separate scorer for low-frequency readings using shared letter and mark patterns, then test on unseen works before changing the support rule.

## Shared letter patterns for rare readings

The [earlier support audit](#limits-of-the-context-correction) found that 833 independent model errors had the correct reading among the candidates but could never be corrected by the context term. We added a [C++ mark scorer](../../../experiments/README.md#shared-letter-patterns-for-rare-readings) that can score any proposed reading. We kept both Q8 checkpoints, their spelling policies, the positions of marks and the 12 candidate limit fixed.

The [training run](pattern-training.json) used 6,997,220 supplied marks from the same 2,266,466 screened words. For each marked letter the network sees the unpointed word, its edges, the distances to each end, local sequences of one to three letters, the pattern of marked positions and the two neighboring words. It never sees the other vowels. Each of five groups sums four hashed embeddings. A hidden layer of 64 units with a rectified linear activation maps the resulting 120 values to scores for 14 nonempty labels. Hash collisions can share parameters between unrelated features.

For checkpoint selection we supplied the reference mark positions on the 86 development reports. Exact words over four epochs went from 5,755 to 5,888, 5,901 and 5,924. We continued from the best checkpoint for two epochs on the 1,244,870 pilot and related marks. This yielded 6,052 and 6,063 of 7,282 words. The last checkpoint matched 20,264 of 21,878 supplied marks. These counts describe the auxiliary task with known placement. The decoded comparisons below use the original model's predicted positions.

At inference, we sum differences in mark scores between each candidate and the Q8 anchor. We scale this term separately for anchors seen fewer than three times in training and those seen at least three times. The independent parent includes the earlier context scorer at 0.125. The adapted parent uses its previous full table without the context scorer. Neither parent changes its earlier coefficients or spelling policy. The new parameters and strengths add 3,180,368 bytes per ranker.

We refit the 49 original coefficients on four development folds at a time and scored the fifth, retaining the previously selected edit costs. Within each anchor group we counted exact words at strengths 0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1 and 1.5. We chose the first maximum. The checkpoint and prior settings had seen development labels. The folds are for selection. The comparison panels, both protected volumes and the al-Ṭūsī control stayed outside this selection.

### Scores by training support

The [independent run](attention/beam-patterns.json) selected 0.5 for unsupported readings and 0.25 for supported readings. This yielded 784 and 5,452 exact words across development folds, up from 776 and 5,449. The [adapted run](adaptation/beam-patterns.json) selected zero for both groups. We retained its previous ranker and measured the prespecified 0.125 diagnostic for both groups.

| Model | Development refit / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Independent with previous context term | 6,224 | 5,680 | 19,359 | 286 |
| Independent with shared patterns | 6,240 | 5,710 | 19,390 | 289 |
| Adapted with previous full table | 6,313 | 5,867 | 19,921 | 280 |
| Adapted with diagnostic weights | 6,297 | 5,869 | 19,920 | 280 |

On the 259 main reports the independent model reached **89.76%**. The scorer changed 530 words, correcting 167 and losing 136. Fifty-seven reports improved, 45 declined and 157 tied. The paired 95% interval from 10,000 resamples within books was −0.010 to +0.292 percentage points. The net gain was 12 in *Kāmil* and 19 in *al-Kāfī*. Exact internal readings gained 23 and correct supplied endings fell by three. On the initial 66 reports the gain of 30 words had an interval of +0.108 to +0.782 points. These are familiar works.

| Independent Q8 anchor on the main reports | Words | Previous exact | New exact | Corrected | Lost |
|---|---:|---:|---:|---:|---:|
| Seen fewer than three times | 2,892 | 1,751 | 1,766 | 134 | 119 |
| Seen at least three times | 18,709 | 17,608 | 17,624 | 33 | 17 |

The new scorer recovered 134 of the 704 errors blocked by an unsupported Q8 anchor and two of the 129 blocked by a fixed competing score. Of the 136 newly recovered cases, most came from the same group that lost 119 previously correct words. The main challenge is deciding when to trust the correction.

Against original Ichkil with reader spelling, the independent system corrected 564 words and lost 956. Its deficit was 392 words, with a paired interval of −2.320 to −1.256 percentage points. It needs another 1,131 net exact words for 95% here. For the adapted model the diagnostic corrected 38 words and lost 39, with an interval of −0.085 to +0.078 points against its previous full ranker.

We checked the two support groups using the original training strings and replayed the scores with PyTorch. The largest absolute difference from native pattern scores was below 0.000016. Every decoded line matched. The hosted tests covered previously unseen words, short and long inputs, sentence boundaries, malformed parameter files and the previous ranker formats.

### Mark network without a count table

We removed the entire count table and earlier context network from the independent model. The [compact scorer](../../../experiments/README.md#using-the-mark-network-without-a-count-table) uses Q8 scores plus the shared mark network. It keeps the original spelling, mark positions and beam. On 86 development reports we tried all 64 pairs from the same strength grid, with internal letters in rows and final letters in columns. The first maximum selected 1 for internal marks and 0.5 for final marks. The resulting development score includes this selection.

A [separate native run](attention/compact-patterns.json) compared the compact and full variants with the original independent Q8 model. Each cell below counts exact words. The main panel intervals use 10,000 paired resamples of reports within books.

| Independent model | Development / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Q8 alone | 6,153 | 5,678 | 19,275 | 287 |
| Q8 and compact scorer | 6,213 | 5,700 | 19,351 | 285 |
| Q8 and full ranker | 6,240 | 5,710 | 19,390 | 289 |

The compact version reached **89.58%** on the main reports, correcting 246 words and losing 170 against Q8 alone. The 95% change was +0.175 to +0.524 percentage points. The full ranker corrected 286 and lost 171 against Q8 alone, a gain of 115 with an interval of +0.309 to +0.749 points. Against the full ranker the compact version lost 39 net words, with an interval of −0.348 to +0.005 points. The interval includes zero and does not establish equivalence. Native outputs matched replay on all reports and maximum absolute error in compact score differences was below 0.000014.

The [Linux CPU benchmark](attention/pattern-speed.json) used the same first eight main reports with 431 input words as the [previous timings](#linux-cpu-measurements). After warming each configuration we timed three fresh processes on one worker, reversing the order on the second repeat. Times include loading both the model and any auxiliary file. Peak RSS can include inherited launcher memory.

| Independent model | Combined bytes | Median seconds | Maximum peak KiB |
|---|---:|---:|---:|
| Q8 alone | 6,594,592 | 0.8691 | 25,096 |
| Q8 and compact scorer | 9,774,960 | 0.9018 | 25,096 |
| Q8 and full ranker | 25,215,861 | 1.0793 | 38,560 |

The compact files save 15,440,901 bytes against the full pair. The two options remain experimental. The smaller panels show mixed results and these comparisons cannot establish performance on unseen editions.

## Checking confidence before a vowel edit

We tested whether a [native confidence check](../../../experiments/README.md#checking-confidence-before-a-vowel-edit) could reduce losses from the shared mark network. We compared the winning readings before and after adding the network's scores to each candidate. The earlier reading comes from the lexical and context ranker for the full model and from the Q8 model with spelling for the compact version. Rejecting a change restores that earlier reading. Neither decoder changes the spelling policy or candidate inventory.

The first rule accepts every proposed edit. Five alternatives require the new winner to beat its nearest rival by at least 0.125, 0.25, 0.5, 1 or 2 score units. Three more use a logistic model with cutoffs of 0.4, 0.5 and 0.6. We selected the first maximum by total exact words on the 86 development reports, keeping reports together in five folds. If accepting every edit wins, we retain that decoder and measure the 0.5 logistic cutoff as a diagnostic only.

We fitted the logistic model only on disagreements where exactly one of the two winners matched the reference. Its score estimates a preference conditional on that choice. It does not estimate the probability that a word is correct. The twelve inputs cover the intercept, the score gaps to the nearest rival and between the two winners under each scoring rule, changes in Q8 internal and ending scores, an ending change, agreement with the Q8 anchor, differences in complete and internal reading frequencies, support for the anchor and a multiple-edit indicator. Frequency and support inputs are zero in the compact decoder. We used the regularized logistic objective with a diagonal penalty of 1 for the intercept and 8 for the other coefficients.

For each held-out development fold the full model refitted its 49 original lexical coefficients on the other four. To train that fold's confidence model we predicted each of the four training folds from coefficients fitted on the remaining three. This excluded the outer fold's labels from both fits. For the final logistic fit we used the predictions on each outer fold. The compact model has no lexical coefficients to refit. Both kept their previously chosen neural checkpoints and edit strengths. Those settings had seen development labels. The folds support model selection, with no comparison-panel labels used to choose a rule.

### Rejected edits

The [full model](attention/full-gate.json) selected the 0.5 logistic cutoff with 6,239 exact words across development folds. Keeping every edit yielded 6,236 and the best simple margin gave 6,238. The final logistic fit had 129 examples. The [compact model](attention/compact-gate.json) selected a margin of 0.125 with 6,215 exact words, two more than keeping every edit. Its logistic fit had 210 examples.

| Selected check | Development refit / 7,282 | Initial / 6,388 | Main / 21,601 | Additional / 321 |
|---|---:|---:|---:|---:|
| Full, accept every edit | 6,240 | 5,710 | 19,390 | 289 |
| Full, logistic 0.5 | 6,248 | 5,695 | 19,371 | 288 |
| Compact, accept every edit | 6,213 | 5,700 | 19,351 | 285 |
| Compact, margin 0.125 | 6,215 | 5,704 | 19,348 | 287 |

A protected word was correct before the mark network and wrong after it. A forgone correction was wrong before the network and correct after it. The remaining rejected edits exchange two incorrect readings. We counted all scored words, even where neither reading matched. Support refers to the Q8 anchor appearing at least three times in the training table. We reconstructed this group for the compact analysis from the training strings.

| Main reports | Proposed changes | Rejected | Protected | Forgone | Both wrong | Net exact |
|---|---:|---:|---:|---:|---:|---:|
| Full, unsupported | 468 | 143 | 36 | 49 | 58 | −13 |
| Full, supported | 62 | 16 | 3 | 9 | 4 | −6 |
| Compact, unsupported | 566 | 47 | 8 | 7 | 32 | +1 |
| Compact, supported | 178 | 35 | 9 | 13 | 13 | −4 |

The full check lost 19 net words on the 259 reports. The paired 95% interval was −0.171 to 0.000 percentage points over 10,000 resamples within books. The compact check lost three, with an interval of −0.070 to +0.046 points. The full check also lost 15 on the initial reports. Keep both existing decoders without a rejection step. Neither result supports a general confidence threshold across editions.

The native checks replayed the previous winner, proposed winner, final winner, twelve confidence inputs and decision score on every input word. The maximum absolute discrepancy in inputs and scores was below 0.000000000000002. All three reading indices and every final native output line matched the independent calculation. Separate tests exercised ties, rejection, agreement, invalid model parameters and alignment of labels with the disagreements used in logistic fitting.

### Fitting the pattern and context scores together

The [joint fit](attention/joint-patterns.json) used every development word where the correct reading occurred among at least two candidates. This supplied 6,779 training decisions for the final fit, compared with 129 examples for the full model's logistic check. We used the original cross-entropy objective and a squared distance penalty of 16 toward the Q8 scores alone. All 52 coefficients were fitted together, including the 49 original features, context score and both pattern scores. After fitting, we clipped the three neural strengths to the supported interval from zero to four.

We interpolated the two coefficient sets on the same five development folds, refitting both versions of the lexical coefficients inside each fold. We retained the original edit costs and previously selected neural strengths on the original side. Interpolation weights 0, 0.25, 0.5, 0.75 and 1 yielded 6,236, 6,234, 6,229, 6,233 and 6,225 exact words. Zero won. The [exported experiment](../../../experiments/README.md#fitting-the-pattern-and-context-scores-together) uses weight 1 as a diagnostic only. It has the same byte count as the original full ranker, and the native output matched score replay for every line.

| Panel | Scored words | Original exact | Joint exact | Words for log loss | Original log loss | Joint log loss |
|---|---:|---:|---:|---:|---:|---:|
| Development refit | 7,282 | 6,240 | 6,234 | 6,779 | 0.2896 | 0.2406 |
| Initial 66 reports | 6,388 | 5,710 | 5,716 | 6,122 | 0.2505 | 0.2144 |
| Main 259 reports | 21,601 | 19,390 | 19,381 | 20,749 | 0.2267 | 0.1953 |
| Additional 7 reports | 321 | 289 | 288 | 299 | 0.1294 | 0.1301 |

Mean negative log probability over reachable references with multiple candidates improved on three panels. This measure ignores words with no correct candidate and is sensitive to probability changes that leave the winning reading unchanged. On the main reports, the joint model corrected 131 words and lost 140. The net change split into +1 for unsupported Q8 anchors and −10 for supported anchors. The paired 95% change was −0.188 to +0.104 percentage points. Keep the original coefficients for exact decoding. Neither this fit nor the confidence rules used the protected volumes or the al-Ṭūsī control.

## Transfer to two Tashkeela works

The [screening record](transfer/transfer-data.json) uses the [same pinned CrispFolio registry](https://github.com/CrispStrobe/CrispFolio/blob/3ff113de0e25ff1dd6245eaef63c903d19d373f7/tool/arabic_vocalized_index.json) as the prior span split. We used five of the six newer Tashkeela entries plus al-Suhaylī's earlier commentary, keeping the commentary and Ibn Hishām's narrative together in training. Taha Zerrouki and Amar Balla released [Tashkeela v0.3](https://doi.org/10.1016/j.dib.2017.01.011) under GPL-2.0-only. See the [recipe and notices](../../../experiments/README.md#transfer-to-two-tashkeela-works) for research scope and attribution. This repository contains aggregate counts only.

| Work | Role | Passages in source | Chunks used | Scored words |
|---|---|---:|---:|---:|
| Ibn Ḥazm, al-Muḥallā | Additional fit | 12,920 | 2,895 | 100,010 |
| al-Suhaylī, al-Rawḍ al-unuf | Additional fit | 12,963 | 3,459 | 100,036 |
| Ibn Hishām, al-Sīra al-nabawiyya | Additional fit | 8,900 | 4,601 | 100,011 |
| al-Shāfiʿī, al-Umm | Additional fit | 43 | 134 | 5,627 |
| al-Wāqidī, al-Maghāzī | History, evaluation | 3,706 | 111 | 4,030 |
| ʿAlī Zayn al-ʿĀbidīn, al-Ṣaḥīfa al-Sajjādiyya | Prayers, evaluation | 471 | 110 | 4,018 |

We cut spans sharing eight normalized words with the earlier supervised split, pilot sources, comparison panels or al-Ṭūsī control. We protected both entire evaluation sources before screening the four training works. Each retained chunk has 8–60 words, at least 90% scorable, with no shared normalized eight-word sequence across retained chunks. We sampled at most one chunk per evaluation passage, stopping at 4,000 scored words per work and retaining the last chunk intact. Exact scoring includes every word with recognized labels and at least one mark. Unmarked words still contribute input context.

These samples measure agreement with two unreviewed transcriptions. Even a densely pointed word may lack intended marks. Shorter quotations, paraphrases and overlap with earlier pretraining remain possible. Neither work can establish accuracy on unseen authors generally. Intervals below resample the 221 passages in pairs within work 10,000 times.

### Frozen readers

The [reader comparison](transfer/transfer-readers.json) used the same text and C++ executable throughout. The spelling rule changed the original Ichkil score by −56 words on the history and +51 on the prayers. Comparing only the combined change of −5 would hide the opposite effects.

| Decoder | History / 4,030 | Prayers / 4,018 | Combined / 8,048 |
|---|---:|---:|---:|
| Original Ichkil, raw | 2,811 | 3,555 | 6,366 |
| Adaptation, raw | 2,748 | 3,586 | 6,334 |
| Original Ichkil, reader spelling | 2,755 | 3,606 | 6,361 |
| Adaptation, reader spelling | 2,693 | 3,635 | 6,328 |
| Adaptation with selected full table | 2,696 | 3,650 | 6,346 |
| Independent Q8 with selected full ranker | 2,529 | 3,383 | 5,912 |

The adapted reader with the selected table corrected 119 of Ichkil's mistakes and introduced 134. Against Ichkil with matched reader spelling, the change was −0.19 percentage points (paired 95% interval −0.80 to +0.40). The adaptation alone lost 33 words with reader spelling and 32 raw. The earlier advantage on ʿUyūn did not carry over to the combined sample.

The full independent ranker corrected 181 and lost 630 against Ichkil with reader spelling, a change of −5.58 points (−6.51 to −4.64). The independent model has its own spelling rules. Of 2,136 errors, 1,728 involved only a wrong choice among nonempty marks, 267 only a placement difference and 141 both. Even perfect choices with this fixed mask could match at most 3,695 history words and 3,945 prayer words, or **7,640/8,048 (94.93%)** together. Exceeding 95% would require at least 7,646 exact words. This ceiling applies only to these transcriptions and this mask.

### Equal training budgets

The [training receipt](transfer/transfer-fit.json) records 955,319 new marked positions. We updated only the compact network, using 1,910,638 positions per epoch in each arm. The first epoch beat the second on development in both arms. The unchanged parent beat both. The [native comparison](transfer/transfer-eval.json) includes the best epoch of each arm for diagnosis.

| Compact model | Dev / 7,282 | Main / 21,601 | History / 4,030 | Prayers / 4,018 | New combined / 8,048 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 6,213 | 19,351 | 2,504 | 3,377 | 5,881 |
| Existing data only | 6,207 | 19,326 | 2,506 | 3,375 | 5,881 |
| Half new positions | 6,209 | 19,319 | 2,525 | 3,375 | 5,900 |

The mixed model corrected 57 words on the new sample and lost 38 relative to the unchanged compact model (+0.24 points, interval +0.012 to +0.461). Relative to equal-budget replay it also gained 19 (+0.013 to +0.453). All 19 came from history. On the main reports, mixing corrected 72 and lost 104 relative to the unchanged model (−0.15 points, interval −0.263 to −0.038). Its loss of seven relative to replay had an interval spanning zero. These are exploratory intervals without adjustment for multiple comparisons.

The mixed model still trailed the independent full ranker by 12 words and original Ichkil with reader spelling by 461 on the new sample. The independent GGUF alone scored 5,890. The adapted reader with the previously rejected diagnostic pattern scorer scored 6,337. Keep the existing defaults. Compare joint placement and vowel choice on a further reviewed work before drawing conclusions about generalization.

## Joint letter scores for the independent decoder

The [joint network](transfer/joint-fit.json) learned from all 9,911,724 letters of 2,572,150 scorable training words. These included 1,959,185 bare letters. We used the earlier screened fit plus the four Tashkeela training works, retaining the [two reserved works](#transfer-to-two-tashkeela-works) for evaluation. This reuses the same private research data and [source notices](../../../experiments/README.md#transfer-to-two-tashkeela-works). No evaluation label supplies an input mask or a source cue. The pilot convention is fixed for all inference.

We trained all sources for four epochs, then resumed the strongest checkpoint on pilot and related sources for two epochs. The first of those two gave 5,368/7,282 exact development words on its own. It matched the supplied pattern of bare and marked letters on 6,382 words. The network needs 4,286,528 bytes before the 12-byte mixing header.

The [C++ decoder](../../../experiments/README.md#joint-letter-scores-for-the-independent-decoder) combines the new scores with the conditional Q8 output **before** spelling and candidate generation. Placement can now add or remove a mark. Vowel choice can change which alternatives enter the 12-reading beam. For each of two configurations we tested 36 pairs of strengths on the 86 development reports. Ties favor lower placement weight and then lower choice weight. The [evaluation record](transfer/joint-eval.json) includes the entire grid. Development scores include selection. The remaining panels have been inspected before and measure agreement with the supplied transcriptions.

| Panel | Scored words | Q8 | Q8 with joint scores | Corrected / lost | Paired 95% change in points |
|---|---:|---:|---:|---:|---:|
| Development | 7,282 | 6,153 | 6,191 | 108 / 70 | +0.121 to +0.924 |
| Main 259 reports | 21,601 | 19,275 | 19,322 | 190 / 143 | +0.050 to +0.373 |
| History and prayers | 8,048 | 5,890 | 5,933 | 109 / 66 | +0.179 to +0.893 |
| Initial 66 reports | 6,388 | 5,678 | 5,705 | 66 / 39 | +0.117 to +0.703 |
| Additional 7 reports | 321 | 287 | 288 | 3 / 2 | −0.522 to +1.739 |

The unranked model selected placement 0 and choice 0.5. Raw bare decisions stayed fixed. Changes in the winning vowel still affected the spelling rules. Among scorable letters on the main reports, spelling added five marks and removed six, with seven placement corrections and four losses. Another 625 letters switched between nonempty marks. On the two Tashkeela works the net gains were 27 words on history and 16 on prayers. The 5,933 combined matches (73.72%) exceed the previous full independent ranker's 5,912, but trail Ichkil's 6,361 with reader spelling. The 19,322 main matches (89.45%) trail the smaller compact decoder's 19,351 and full ranker's 19,390.

With the full ranker, zero on both axes retained 6,240 development matches. The diagnostic run at 0.125 on each axis lost 50 development words and ten main words. It gained 19 words on history and prayers, where it corrected 36 placements and lost five. These opposing effects warrant a separate test of source conventions. Keep the existing ranker unchanged.

The largest absolute difference between Python and native auxiliary scores across 170,365 letters was 0.00001145. Both configurations reproduced every decoded output line from independent score mixing followed by native spelling and optional ranking. The hosted checks also covered malformed headers, truncated files, bare letters, short words and context boundaries. Intervals use 10,000 paired report resamples within work. They exclude training variation and have no adjustment for multiple comparisons.

### Matching the Tashkeela source convention

On **6,949 words from two additional authors**, the source-calibrated decoder matched **5,807 (83.57%)**, up from **5,488 (78.98%)** with the independent Q8 alone. The 319-word gain reduced exact-word errors by 21.8%. It closed 319 of the 515 words separating the independent model from Ichkil with reader spelling. Ichkil still led by 196 words, or 2.82 percentage points.

The [source comparison](transfer/joint-source.json) uses the [same network and a different source input](../../../experiments/README.md#matching-the-tashkeela-source-convention). The four extra works remained outside network training. After screening against prior sources and panels, we sampled at most one chunk per passage. Every passage from the two new test works was protected before sampling the calibration works. The al-Jaṣṣāṣ excerpt supplied fewer than 4,000 eligible words. Both test works are excerpts. An author held out of this experiment can still have appeared in earlier pretraining.

| Author and work | Role | Passages | Scored words | Q8 | Pilot settings | Tashkeela settings | Ichkil |
|---|---|---:|---:|---:|---:|---:|---:|
| al-Ājurrī, Akhlāq ḥamalat al-Qurʾān | Calibration | 125 | 4,007 | 2,983 | 2,993 | 2,962 | — |
| al-Bukhārī, Kashf al-asrār | Calibration | 75 | 4,050 | 3,033 | 3,061 | 3,259 | — |
| Ibn Qayyim, al-Ṭuruq al-ḥukmiyya | New test | 81 | 4,026 | 3,209 | 3,227 | 3,363 | 3,500 |
| al-Jaṣṣāṣ, Aḥkām al-Qurʾān | New test | 59 | 2,923 | 2,279 | 2,299 | 2,444 | 2,503 |

Both placement and choice selected 1.0, the upper edge of the development grid. On 8,057 calibration words, unchanged Q8 matched 6,016, choice alone matched 6,095, placement alone matched 6,144 and the combination matched 6,221. The combined gain came from one work. On the two new test works, changing only the source category at the earlier strengths gained two words over the pilot settings, from 5,526 to 5,528. Changing the strengths at that source gave another 279.

| Reference on the two new works | Corrected | Lost | Paired 95% change in points |
|---|---:|---:|---:|
| Independent Q8 | 471 | 152 | +3.88 to +5.32 |
| Joint network with pilot settings | 383 | 102 | +3.39 to +4.73 |
| Ichkil with reader spelling | 461 | 657 | −3.91 to −1.74 |

Relative to the Q8 model, the native decoder added 156 marks and removed 321 on scored words. Of these 477 changes, 421 restored the supplied placement and 56 lost a match. Another 538 letters switched between nonempty marks. Native auxiliary scores differed from Python by at most 0.00001145 across calibration, new test and earlier samples. The native output matched score replay line for line.

On the earlier two samples the same settings gained 140 words over Q8 on history and lost 112 on prayers. Their combined change of +28 had a paired interval of −0.34 to +1.03 points. Calibration for one source does not establish a general pointing convention. Use this profile experimentally. All four source files carry the same Tashkeela attribution and research limits as the [earlier study](#transfer-to-two-tashkeela-works). The intervals sample passages within works and do not estimate uncertainty across authors or editions.

## Fixed and same-edition joint profiles

The [native profile fitter](../../../experiments/README.md#fitting-the-joint-decoder-to-a-pointed-sample) can calibrate the independent Q8 directly or combine the joint network with the adapted Ichkil reader and its full table. For the latter, the decoder maps the 16 reader outputs to 15 joint labels, taking the larger of the two bare scores. It mixes the scores before spelling and word ranking. These results concern the independent model and an Ichkil derivative separately.

The [four additional works](transfer/joint-panels.json) came from [Tashkeela v0.3 in CrispFolio](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/7413552d3bfec3a2a940a20c8076929b42942eaf). The same [attribution and research conditions](../../../experiments/README.md#transfer-to-two-tashkeela-works) apply. We reused the screened corpora and the earlier sampling procedure, excluding overlaps with the training data, previous calibration and evaluation works, pilot split and controls. Each passage contributes at most one chunk of 8–60 words with at least 90% scorable words. We checked normalized eight-word overlap across all sampled passages. Shorter repeated phrases and prior pretraining remain possible.

| Group | Works | All scored words | Same-edition labels | Remaining words |
|---|---|---:|---:|---:|
| Earlier legal works | Ibn Qayyim and al-Jaṣṣāṣ | 6,949 | 1,401 | 5,548 |
| History and prayers | al-Wāqidī and ʿAlī Zayn al-ʿĀbidīn | 8,048 | 1,486 | 6,562 |
| Additional works | al-Juwaynī, al-Zaylaʿī, al-Shawkānī and Ibn Taymiyya | 4,845 | 957 | 3,888 |

The fixed comparison uses all words, with weights selected on 8,057 words from al-Ājurrī and al-Bukhārī. It transfers no sample-specific edit table. The other comparison uses the first fifth of each work's randomly sampled passages, rounded down, to fit the weights and edits for that work. It scores the remaining passages only. Calibration cost ranges from 94 to 819 labeled words per work. The [score digests](transfer/joint-cache.json) identify identical bare inputs for all comparisons. Intervals use 10,000 paired resamples of reports within work. They describe the sampled passages, excluding variation across authors and training runs.

### Effect of reader spelling

In the [first run](transfer/joint-profiles.json), each decoder kept its usual spelling rules. The independent model selected weights 1 and 1 for placement and choice. The adapted reader selected 2 and 0.25. On the additional works it reached 4,118/4,845, ahead of Ichkil with reader spelling (4,087) and behind Ichkil with its original spelling (4,151). The two baselines differ by 64 words on those same inputs. That finding motivated the spelling experiment below. Treat its results as exploratory even on the additional works. No target labels participated in the shared grid search.

### Selecting spelling and weights together

The [second run](transfer/joint-auto.json) let the grid search keep or bypass the usual spelling transformations. The independent model retained its settings. The adapted reader selected raw spelling, placement 1 and choice 0.25, matching 6,767 calibration words compared with 6,664 under mandatory reader spelling. No evaluation work selected these fixed weights. All scores below include the last letter of the word.

| Fixed comparison | Words | Independent Q8 | Independent with joint network | Adapted with full table | Adapted with table and joint network | Original Ichkil, raw |
|---|---:|---:|---:|---:|---:|---:|
| Earlier legal works | 6,949 | 5,488 | 5,807 | 6,028 | 6,223 | 6,165 |
| History and prayers | 8,048 | 5,890 | 5,918 | 6,346 | 6,359 | 6,366 |
| Additional works | 4,845 | 3,680 | 3,834 | 4,086 | 4,160 | 4,151 |
| **All eight works** | **19,842** | **15,058** | **15,559** | **16,460** | **16,742** | **16,682** |

The joint network improved independent Q8 from 75.89% to 78.41%. The adapted reader reached 84.38% against 84.07% for raw Ichkil. Its 60-word lead split into +58 on the earlier legal works, −7 on history and prayers and +9 on the additional works. The three respective paired 95% intervals in percentage points were +0.36 to +1.32, −0.76 to +0.59 and −0.28 to +0.65. The adapted reader led on six works. Omitting any one work left a lead between 0.13 and 0.64 points. This range describes sensitivity to individual works and does not provide a confidence bound.

### How much the pointed sample helps

The same-edition experiment used 3,844 labels in 98 passages across eight works, leaving 15,998 words in 409 passages to score. Both CrispNLP configurations fit weights, spelling and repeated edits. For an equal-label reference we selected the better of original and reader spelling on the same samples of Ichkil outputs, then applied the same correction thresholds. The uncalibrated reference is the original raw output. The table shows exact matches on identical remaining passages in each row.

| Decoder | Fixed | Refit spelling and weights | Also learn edits | Final agreement |
|---|---:|---:|---:|---:|
| Independent | 12,530 | 12,732 | 13,146 | 82.17% |
| Adapted | 13,482 | 13,750 | 14,112 | 88.21% |
| Original Ichkil | 13,440 | 13,501 (spelling only) | 14,087 | 88.05% |

The independent model gained 616 words (+3.85 points) and the adapted reader gained 630 (+3.94 points). Both improved seven works and lost one word on the eighth. History contributed 411 and 382 of their respective gains. On prayers, each selected standard spelling and reduced both weights to 0.125. That recovered 112 independent and 57 adapted words versus the fixed settings. The higher placement and choice weights selected on the history were both 2. A single Tashkeela-wide policy misses this difference.

Against equally calibrated Ichkil, the adapted reader led by 25 words, with four wins and four losses by work. Each group's paired interval included zero. Omitting one work at a time moved the pooled difference from −0.06 to +0.30 points. The independent model trailed by 941 words. These unreviewed sources do not demonstrate consistent superiority or 95% accuracy. Keep both profiles optional.

The [aggregate checks](transfer/joint-totals.json) include changes with equal weight per work. The native fitter's shared calibration choices matched a separate enumeration of all 72 settings. Replaying the saved logits with independently mixed scores and applying the exported edits reproduced native predictions. The hosted checks also exercised existing decoder modes, the wrapper, empty supervision, a mismatched decoder type and trailing profile data. The trained network and profiles remain private research artifacts.

## Expanding the Tashkeela training sample

How much can the independent reader gain from more text with the same label conventions? The [screen](expanded/expanded-data.json) reserved the eight works above and the two shared calibration works in full before collecting additional training spans. It retained the same 200 calibration passages byte for byte. The same [CrispFolio inventory and Tashkeela terms](../../../experiments/README.md#transfer-to-two-tashkeela-works) apply.

| Training work | Earlier eligible words | Expanded eligible words |
|---|---:|---:|
| al-Muḥallā | 100,010 | 398,870 |
| al-Rawḍ al-unuf | 100,036 | 417,064 |
| al-Sīra al-nabawiyya | 100,011 | 30,467 |
| al-Umm | 5,627 | 5,624 |
| Total | 305,684 | 852,025 |

The order matters. Each accepted training span excludes overlapping material later in the screen. The first two works now contribute 95.8% of the added corpus. This experiment changes both the amount of data and the balance of sources.

The [mixed fit](expanded/joint-fit.json) combined those words with 2,266,466 earlier words. Its best standalone letter network got 5,384/7,282 pilot development words right, up from 5,368. The [specialist](expanded/special-fit.json) used only these four training works and selected epoch four on the shared calibration works (5,038/8,057). The [C++ comparison](../../../experiments/README.md#training-on-the-expanded-tashkeela-sample) also tested the average of their scores before deciding which letters take a mark. Each decoder chose its network, spelling and weights using the two shared calibration works. The eight previously measured works remain exploratory and unreviewed.

### Fixed profiles on 19,842 words

Both decoders selected the average on calibration. The independent model retained standard spelling and both weights at 1. The adapted reader kept raw spelling, placement 1 and choice 0.25. The [paired results](expanded/expanded-eval.json) compare each candidate with the earlier scorer on identical inputs. Intervals use 10,000 paired report resamples within work and exclude uncertainty about new authors and training runs.

| Scorer | Independent calibration | Independent exact | Adapted calibration | Adapted exact |
|---|---:|---:|---:|---:|
| Earlier | 6,221 | 15,559 | 6,767 | 16,742 |
| Expanded mixture | 6,256 | 15,625 | 6,775 | 16,765 |
| Specialist | 6,248 | 15,448 | 6,774 | 16,778 |
| Average | 6,275 | 15,632 | 6,784 | 16,791 |

Independent Q8 improved from 78.41% to 78.78%. The average corrected 460 words and lost 387 (+0.37 percentage points, 95% interval +0.08 to +0.65). The single expanded network got within seven words of the average at half the scorer size. The specialist alone lost 111 words despite its calibration gain.

The adapted reader improved from 84.38% to 84.62%. It corrected 189 words and lost 140 (+0.25 points, +0.07 to +0.42). Against original Ichkil at 16,682/19,842 (84.07%), it corrected 454 and lost 345 (+0.55 points, +0.21 to +0.89). It matched 59,914 supplied marks versus Ichkil's 59,934 out of 62,775. The exact-word advantage does not extend to every metric.

### Same-edition profiles on 15,998 words

The same 3,844 labels as before were available to all systems for edition calibration. The independent average improved from 13,146 to 13,188 (82.44%, change +0.26 points, −0.06 to +0.58). The adapted average improved from 14,112 to 14,165 (88.54%, change +0.33 points, +0.04 to +0.62). Equally calibrated Ichkil scored 14,087 (88.05%). The adapted lead was 78 words (+0.49 points, +0.08 to +0.89), with 64 from al-Maghāzī alone.

Each column below gives the net change in exact words. The fixed columns include all sampled passages. The same-edition columns exclude the first fifth of passages per work used to fit each profile.

| Work | Fixed independent vs earlier | Fixed adapted vs Ichkil | Same-edition independent vs earlier | Same-edition adapted vs Ichkil |
|---|---:|---:|---:|---:|
| al-Ṭuruq al-ḥukmiyya | +30 | +68 | +39 | −2 |
| Aḥkām al-Qurʾān | +4 | +34 | −7 | −15 |
| al-Maghāzī | +36 | −29 | +14 | +64 |
| al-Ṣaḥīfa al-Sajjādiyya | −25 | 0 | −1 | +34 |
| al-Waraqāt | +29 | −12 | +3 | −12 |
| Naṣb al-rāya | +1 | +8 | −7 | −2 |
| Nayl al-awṭār | 0 | +27 | +6 | −6 |
| al-Siyāsa al-sharʿiyya | −2 | +13 | −5 | +17 |
| Total | +73 | +109 | +42 | +78 |

The adapted reader won five works and tied one with fixed settings. With equal calibration it won three and lost five. Removing any one work kept the pooled adapted lead positive, ranging from +0.26 to +0.87 points fixed and +0.11 to +0.68 with calibration. The independent model lost to Ichkil on all eight works in both comparisons. Of its 4,210 fixed errors, 3,091 had the correct placement but a wrong mark, 881 had placement errors only and 238 had both. Improving vowel choice is the largest remaining opportunity.

Maximum absolute logit discrepancies against PyTorch were 0.00001336 for the mixture, 0.00001145 for the specialist and 0.00000763 for the average, rounded up. Native averaged logits exactly matched the mean of the two native arrays. Final native output matched separate score replay on all three new fixed profiles per decoder. The five hosted native checks and the export checks passed, including rejection of a mismatched training receipt and an existing destination file. All new weights remain private research artifacts. The default decoder is unchanged.

## Word sequence context

The [earlier independent reader](#expanding-the-tashkeela-training-sample) chose the wrong mark on 3,091 words where all positions were correct. To test whether more context helps, the [sequence scorer](../../../experiments/README.md#training-a-word-sequence-scorer) reads up to 64 words in both directions. Two bidirectional LSTM layers encode each word from its spelling, affixes, length and source category. A separate path encodes each letter and its position. Together they score the bare label and 14 marks. The scorer sees unpointed text only. It adds 2,156,047 parameters (8,624,200 bytes) to the base reader. Including the two earlier letter networks brings that cost to 17,197,256 bytes.

Both training runs used the [same screened pool](expanded/expanded-data.json) of 3,118,491 words and 12,070,847 supervised letters. The seven source groups were the pilot, related material, Hadith API and four separate Tashkeela works. The [full run](sequence/sequence-fit.json) saw all training blocks each epoch. The [balanced run](sequence/balanced-fit.json) sampled blocks so each group's expected word count scaled with the square root of its size. Over nine epochs they processed 28,066,419 and 10,792,400 supervised words respectively, including repeats. The comparison changes both sampling and training budget.

The full scorer won on the two shared calibration works with 5,280/8,057 exact words at epoch seven. The balanced scorer reached 5,224 at epoch nine. These counts measure the raw letter predictions before combining them with Q8 or the adapted reader. The next comparison uses the full checkpoint throughout. The eight works remain an exploratory panel of previously measured, unreviewed passages.

### How much the context model adds

The [native comparison](sequence/sequence-eval.json) tests three options. The previous scorer averages the two letter networks. The sequence scorer uses the new word model alone alongside the base reader. The combined scorer averages these two sets of logits before computing the bare margin and the relative mark scores. Both decoders chose the combined scorer on calibration. The adapted margin there was only three words. The fixed independent profile kept standard spelling and weights of 1 and 1. The adapted profile kept raw spelling and weights of 1 and 0.25.

| Scorer | Independent calibration | Independent fixed | Adapted calibration | Adapted fixed |
|---|---:|---:|---:|---:|
| Previous | 6,275 | 15,632 | 6,784 | 16,791 |
| Sequence | 6,233 | 15,599 | 6,763 | 16,757 |
| Combined | 6,298 | 15,713 | 6,787 | 16,882 |

Replacing both letter networks with the sequence scorer lost 33 independent and 34 adapted words. Combining them improved both readers. The fixed evaluation includes all 19,842 words. The edition-specific comparison uses 3,844 labels to fit each system on the first fifth of sampled reports per book, then scores the remaining 15,998 words.

| Reader and supervision | Previous | Combined | Net gain | Gain in points (95% interval) | Matched Ichkil |
|---|---:|---:|---:|---:|---:|
| Independent, fixed | 78.78% | 79.19% | +81 | +0.41 (+0.12 to +0.70) | 84.07% |
| Independent, same edition | 82.44% | 83.32% | +141 | +0.88 (+0.56 to +1.21) | 88.05% |
| Adapted, fixed | 84.62% | 85.08% | +91 | +0.46 (+0.30 to +0.62) | 84.07% |
| Adapted, same edition | 88.54% | 89.45% | +145 | +0.91 (+0.60 to +1.22) | 88.05% |

Intervals resample reports in pairs within work 10,000 times and do not account for different authors, training seeds or calibration passages. The fixed independent reader corrected 390 words and lost 309. Errors with correct mark positions but incorrect marks fell from 3,091 to 2,981. Pure placement errors rose from 881 to 928. Errors involving both fell from 238 to 220. The number of correct internal readings fell by 12, while errors confined to the ending fell by 93. This leaves 2,446 errors involving only internal letters. The independent model still trails original Ichkil by 969 words with fixed settings and equally calibrated Ichkil by 758.

### Where the advantage over Ichkil holds

The following counts compare independent Q8 with its previous scorer and the adapted reader with Ichkil. A positive value means more exact words for the combined model.

| Work | Fixed independent vs previous | Fixed adapted vs Ichkil | Same-edition independent vs previous | Same-edition adapted vs Ichkil |
|---|---:|---:|---:|---:|
| al-Ṭuruq al-ḥukmiyya | −16 | +90 | −3 | +24 |
| Aḥkām al-Qurʾān | −1 | +47 | +17 | −48 |
| al-Maghāzī | +49 | −4 | +99 | +221 |
| al-Ṣaḥīfa al-Sajjādiyya | +15 | +19 | +3 | +34 |
| al-Waraqāt | +14 | −17 | +25 | −12 |
| Naṣb al-rāya | +5 | +11 | −10 | 0 |
| Nayl al-awṭār | +10 | +34 | +9 | −4 |
| al-Siyāsa al-sharʿiyya | +5 | +20 | +1 | +8 |
| Total | +81 | +200 | +141 | +223 |

With fixed settings the adapted reader won six works over original Ichkil, correcting 528 words and losing 328 (+1.01 points, interval +0.66 to +1.35). Leaving out one work at a time kept the difference between +0.70 and +1.29 points. The reader also matched 59,956 of 62,775 supplied marks, 22 more than Ichkil.

With equal edition calibration the adapted reader won four works, tied one and lost three (+1.39 points pooled, interval +0.92 to +1.88). On al-Maghāzī it fitted 23 edits from 792 labels, selected both weights at 2 and scored 2,831/3,238 against 2,610 for Ichkil. Across the other seven works combined, the lead was just two words (11,479 versus 11,477 out of 12,760). This panel does not establish a general advantage across editions or 95% accuracy.

The largest absolute logit discrepancies against PyTorch were below 0.000025 for the sequence network and 0.000013 for the combined network. The C++ average exactly matched the mean of the two native arrays. Separate replay reproduced fixed predictions and the same-edition edits. The hosted checks also verified influence in both directions beyond the previous two-word context, the reset at 64 words, short blocks, malformed models and byte-identical combined exports. The new networks remain private research artifacts under the [same source conditions](../../../experiments/README.md#transfer-to-two-tashkeela-works). No default changed.

## Separate word ending weights

Does the context model deserve more weight on the last letter? The [split fitter](../../../experiments/README.md#fitting-word-endings-separately) starts from the combined scorer above. It fixes spelling, fits the two ending weights and then revisits the two internal weights. Each step retains the previous choice on a tie. The [paired results](sequence/endings.json) reuse the eight development works, with the same calibration labels and exact-word metric.

| Reader and supervision | Earlier exact | Split exact | Corrected / lost | Change in points (95% interval) | Matched Ichkil |
|---|---:|---:|---:|---:|---:|
| Independent, fixed | 15,713 | 15,713 (79.19%) | 0 / 0 | 0 | 16,682 (84.07%) |
| Independent, same edition | 13,329 | 13,326 (83.30%) | 127 / 130 | −0.02 (−0.23 to +0.19) | 14,087 (88.05%) |
| Adapted, fixed | 16,882 | 16,895 (85.15%) | 77 / 64 | +0.07 (−0.05 to +0.18) | 16,682 (84.07%) |
| Adapted, same edition | 14,310 | 14,327 (89.55%) | 97 / 80 | +0.11 (−0.08 to +0.29) | 14,087 (88.05%) |

On the 8,057 shared calibration words the independent model kept both weights at 1 throughout and matched 6,298 words. On individual editions it recovered 16 supplied endings but lost five internal readings overall. The adapted model kept raw spelling and placement weight 1. Doubling the choice weight from 0.25 to 0.5 on endings raised its calibration count from 6,787 to 6,796. In fixed evaluation it recovered 16 supplied endings and lost one internal reading. All intervals for the change in exact words include zero.

The fixed adapted model led original Ichkil by 213/19,842 words across six wins and two losses (+1.07 points, paired report interval +0.71 to +1.44). With 3,844 labels for each system, the adapted lead was 240/15,998 (+1.50 points, +1.01 to +2.01). Al-Maghāzī accounted for 243 extra matches, leaving a deficit of three across the other seven works. This concentration limits what the pooled result says about new editions. The option remains experimental. Hosted native checks covered both profile formats, rejection of malformed inputs, replay of the selection grid and final decoded text.

## Source-conditioned GRU

Can a larger independent base reader close the remaining gap? We trained [a new model](../../../experiments/README.md#training-a-source-conditioned-gru) with 5,273,487 parameters from scratch. Three bidirectional GRU layers feed two attention blocks and a 15-way mark classifier. Four source groups account for 83,215 pilot words, 317,726 related words, 1,865,525 hadith words and 852,025 Tashkeela words. No evaluation work appears in this split. The model learns a vector for each group. Export folds the Tashkeela vector into the character embeddings.

The [mixed training run](sequence/gru-initial.json) selected epoch eight with 5,714/8,057 raw exact calibration words. A [second phase](sequence/gru-fit.json) used only the Tashkeela training works and the same unpadded window boundaries as native inference. Across four epochs it matched 5,380, 5,449, 5,425 and 5,465 words. We kept epoch eight. The SHA-256 digests of both GGUF exports and the probe remained unchanged. The F32 file is 21,092,768 bytes and Q8 is 7,665,056 bytes.

### Comparing one and two independent readers

The [native evaluation](sequence/gru-eval.json) tests the new Q8, the earlier independent Q8 and their equal average. The pair averages logits before applying the same combined word and letter context scorer as above. Each system selects spelling and context weights on the two shared calibration works. The pair selected standard spelling and 0.125 for both placement and mark choice. The GRU with context chose 2 and 0.125. The fixed profiles use no words from the target editions. The same-edition profiles refit on the first fifth of reports per work and include learned edits. We did not refit the two bare Q8 baselines.

| Reader | Calibration / 8,057 | Fixed / 19,842 | Same edition / 15,998 |
|---|---:|---:|---:|
| Previous Q8 alone | 6,016 | 15,058 (75.89%) | — |
| New GRU Q8 alone | 5,719 | 15,303 (77.12%) | — |
| Previous Q8 with context | 6,298 | 15,713 (79.19%) | 13,329 (83.32%) |
| New GRU Q8 with context | 5,830 | 15,356 (77.39%) | 12,961 (81.02%) |
| Both independent Q8s with context | 6,377 | **15,883 (80.05%)** | **13,580 (84.89%)** |
| Original Ichkil, with matched supervision | — | 16,682 (84.07%) | 14,087 (88.05%) |

The new Q8 alone improved by 245 words over the earlier Q8 alone. The direction varied sharply by work, from +864 on al-Maghāzī to −615 on al-Ṣaḥīfa. Replacing the earlier Q8 under the context scorer lost 357 fixed words and 368 with edition calibration. Averaging the two readers instead improved on the previous reader with context on every work under fixed settings.

| Work | Fixed gain over previous with context | Same-edition gain | Fixed gap to Ichkil | Same-edition gap to Ichkil |
|---|---:|---:|---:|---:|
| al-Ṭuruq al-ḥukmiyya | +47 | +40 | −157 | −173 |
| Aḥkām al-Qurʾān | +6 | +23 | −131 | −128 |
| al-Maghāzī | +24 | +173 | −64 | +207 |
| al-Ṣaḥīfa al-Sajjādiyya | +62 | −25 | −223 | −198 |
| al-Waraqāt | +13 | −13 | −72 | −90 |
| Naṣb al-rāya | +3 | +19 | −22 | −22 |
| Nayl al-awṭār | +9 | +20 | −93 | −76 |
| al-Siyāsa al-sharʿiyya | +6 | +14 | −37 | −27 |
| Total | +170 | +251 | −799 | −507 |

With fixed settings the pair corrected 548 words and lost 378 (+0.86 points, paired 95% report interval +0.53 to +1.19). Omitting any one work kept the gain between +0.68 and +0.97 points. Errors with the right mark positions but the wrong marks fell from 2,981 to 2,836. Placement-only errors fell by one to 927 and mixed errors fell from 220 to 196. With same-edition calibration the pair corrected 574 and lost 323 (+1.57 points, +1.16 to +1.97). Six works improved, with 173 of 251 extra matches on al-Maghāzī. The two Q8s still trail Ichkil on these unreviewed development works overall. The cost includes a second base inference pass and 7,665,056 extra bytes. No default or distributed weights changed.

### Checking the GRU export

On 1,024 probe positions the largest absolute difference from PyTorch logits was 0.00002385 for native F32 and 0.27153 for Q8, rounded up. F32 matched all winning classes and Q8 changed six. On 34,151 real calibration letters the F32 to Q8 difference averaged 0.01150 and peaked at 0.39770. Quantization changed 25 winning labels and reduced raw exact matches from 5,714 to 5,712. Standard spelling recovered a net seven. Independent replay of the averaged arrays reproduced the C++ profile search on the shared sample and decoded output on the evaluation works. Pairing a model with itself reproduced its single-model output in a separate wrapper check. Both fits and probes are private research artifacts under the [same source conditions](../../../experiments/README.md#transfer-to-two-tashkeela-works).

## Calibrating the reader scores

The independent GRU gained 864 words over the earlier Q8 on al-Maghāzī and lost 615 on al-Ṣaḥīfa. Should those two readers always get equal weight? We [fitted three C++ profiles](../../../experiments/README.md#calibrating-the-reader-scores) to the earlier base reader, the GRU and the combined context scorer. The adapted experiment replaces the earlier base with the Ichkil-derived reader and uses its ranker. It therefore adds GRU inference to the previous adapted system. Only the independent experiment is free of Ichkil weights.

- **Weights only** learns how much to trust each network for placement and vowel choice, separately for internal letters and endings.
- **Letter offsets** adds corrections for word boundaries and the previous, current and next letters.
- **Choice only** uses the first fit for the bare margin and the second for the relative scores of nonempty marks. We added this comparison after inspecting the placement errors below.

The [paired results](sequence/calibration.json) include all three fits. Fixed profiles use 8,057 words from the same two calibration works as before. They transfer no lexical edits. The same-edition profiles use the first 98 reports in total across eight works, with 3,844 labels, and retain the repeated-edit rules. Each column scores identical words, including bare positions and endings. These are exploratory development comparisons. The earlier reader in each group is the previous two-Q8 pair or the adapted reader with separate ending weights.

| Reader and fit | Shared calibration / 8,057 | Fixed / 19,842 | Same edition / 15,998 |
|---|---:|---:|---:|
| Independent, earlier | 6,377 | 15,883 (80.05%) | 13,580 (84.89%) |
| Independent, weights only | 6,379 | 15,888 (80.07%) | 13,698 (85.62%) |
| Independent, letter offsets | 6,597 | 15,690 (79.07%) | **13,815 (86.35%)** |
| Independent, choice only | 6,494 | 15,835 (79.81%) | 13,643 (85.28%) |
| Ichkil with matched supervision | — | 16,682 (84.07%) | 14,087 (88.05%) |
| Adapted, earlier | 6,796 | 16,895 (85.15%) | 14,327 (89.55%) |
| Adapted, weights only | 6,802 | **16,950 (85.42%)** | 14,270 (89.20%) |
| Adapted, letter offsets | 6,981 | 16,531 (83.31%) | **14,423 (90.16%)** |
| Adapted, choice only | 6,867 | 16,884 (85.09%) | 14,337 (89.62%) |

### Which changes transferred

The two shared calibration works favored letter offsets in both groups. Transferring them to the eight other works lost 193 independent and 364 adapted words relative to the earlier profiles. Independent errors involving only mark choice fell from 2,836 to 2,660 but errors involving only placement rose from 927 to 1,262. For the adapted reader those counts went from 2,041 to 1,924 and from 785 to 1,247 respectively. Holding the raw placement decision fixed recovered 145 independent and 353 adapted words over transferring all offsets. It still trailed weights alone by 53 and 66 words.

The fixed weights-only fit corrected 302 independent words and lost 297 (+0.03 points, paired 95% report interval −0.25 to +0.30). This leaves the independent reader 794 words behind Ichkil. The adapted fit corrected 173 and lost 118 (+0.28 points, +0.11 to +0.46). It beat Ichkil by 268 words (+1.35 points, +0.99 to +1.71) with seven wins and a loss of 19 on al-Waraqāt. These intervals resample paired reports within works, leaving the calibration sample and the set of works fixed.

### Same-edition improvements

With examples from each target edition, the independent offset model corrected 587 words and lost 352 (+1.47 points, +1.03 to +1.93). Placement-only errors fell from 518 to 326. Wrong marks at the right positions still accounted for 1,738 of the remaining 2,183 errors. The adapted offset model corrected 412 words and lost 316 (+0.60 points, +0.21 to +1.01). Its lead over equally calibrated Ichkil was 336 words (+2.10 points, +1.62 to +2.60).

| Work | Independent gain over previous | Independent vs Ichkil | Adapted gain over previous | Adapted vs Ichkil |
|---|---:|---:|---:|---:|
| al-Ṭuruq al-ḥukmiyya | +50 | −123 | +2 | +35 |
| Aḥkām al-Qurʾān | +41 | −87 | +58 | +10 |
| al-Maghāzī | +59 | +266 | +45 | +288 |
| al-Ṣaḥīfa al-Sajjādiyya | +19 | −179 | −77 | −43 |
| al-Waraqāt | +19 | −71 | +31 | +19 |
| Naṣb al-rāya | +12 | −10 | +1 | +1 |
| Nayl al-awṭār | +27 | −49 | +15 | +14 |
| al-Siyāsa al-sharʿiyya | +8 | −19 | +21 | +12 |
| Total | +235 | −272 | +96 | +336 |

The independent fit gained exact words on every work over its predecessor but still trailed Ichkil on seven works. Al-Maghāzī supplied 288 of the adapted lead of 336, leaving 48 extra matches on the other seven works combined. This limited spread matters when choosing a reader for a new edition.

The [cache inventory](sequence/pair-cache.json) binds the two new score arrays to their GGUF and context hashes and to the earlier input cache. The test reconstructed every earlier baseline count per work, checked every decoded report against separate coefficient and edit replay, and compared live GGUF inference on the first report of each test partition. Two shared calibration reports also gave byte-identical profiles with live and cached inputs. The choice-only check preserved every raw placement decision of the weights-only model before spelling, ranking and edition edits. The [training terms](../../../experiments/README.md#transfer-to-two-tashkeela-works) still apply. The model files and sample profiles remain private.

### Changing the calibration sample

How much did the first fifth of reports matter? For each book we took three successive disjoint blocks of the same size, each containing the floor of one fifth of that book’s reports. We fitted one profile per block and a fourth using all three. Every row below scores **the same 8,289 words in 213 remaining reports**. Every system received the same labeled reports within a row. This is a smaller comparison than the 15,998-word test above.

| Calibration reports | Labeled words | Independent with offsets | Ichkil with matched supervision | Adapted with offsets | Adapted lead in points (95% interval) |
|---|---:|---:|---:|---:|---:|
| First 98 | 3,844 | 7,197 (86.83%) | 7,309 (88.18%) | 7,482 (90.26%) | +2.09 (+1.41 to +2.78) |
| Second 98 | 3,956 | 7,227 (87.19%) | 7,302 (88.09%) | 7,502 (90.51%) | +2.41 (+1.70 to +3.15) |
| Third 98 | 3,753 | 7,230 (87.22%) | 7,285 (87.89%) | 7,516 (90.67%) | +2.79 (+2.05 to +3.55) |
| All 294 | 11,553 | 7,273 (87.74%) | 7,409 (89.38%) | 7,584 (91.49%) | +2.11 (+1.43 to +2.84) |

The [sample comparison](sequence/samples.json) reused the full offset model and the same Ichkil spelling and repeated-edit policy. The three individual samples produced seven adapted wins apiece, with one loss each on al-Ṣaḥīfa. Excluding al-Maghāzī, the adapted leads fell to 30, 76 and 68 words. With all three samples the lead outside al-Maghāzī was 44 words. Pooling improved all systems but increased the independent deficit to 136 words. The repeated test suffix and shared training runs mean these are dependent comparisons. They measure sensitivity to the annotated passages within known editions. They cannot establish 95% correctness or predict performance on new works.

## Evidence from repeated words

Can a second occurrence resolve an ambiguous reading? The [C++ decoder](../../../experiments/README.md#using-other-occurrences-of-a-word) consults four sources for an exact unpointed spelling. It counts readings in the training data, counts them beside a matching left or right neighbor, sums the reader’s own probabilities in other reports from the book, and optionally counts marks in the pointed calibration sample. It excludes the current report in full. Only the relative scores of nonempty marks can change before spelling, ranking and edition edits. Only profiles that use votes from other reports buffer the document.

The [training table](votes/table.json) uses the same 3,118,491 screened words as the GRU. It retains 68,954 spellings and 285,504 directional pairs in 10,691,238 bytes. We selected separate strengths for internal letters and endings on **two calibration works only**. Starting from zero we tried each source in order, first internally and then on endings. Each step kept the smallest strength tied for the most exact words. The [search and paired counts](votes/votes.json) include a training-only control that zeros the last two sources without refitting.

For fixed transfer we reused the [weights-only profiles](#calibrating-the-reader-scores) and all 8,057 shared calibration labels for selection. For same-edition use we simulated adaptation on those two works, fitting offsets and edits on the first fifth of reports from each and selecting strengths on the rest. We then fitted those offsets and edits separately for each test work. The eight familiar works use the same 3,844 labels as before. Ichkil receives the same sample for its own spelling and repeated edits.

| Reader and supervision | Previous | Training counts only | Selected votes | Corrected / lost | Change in points (95% interval) | Matched Ichkil |
|---|---:|---:|---:|---:|---:|---:|
| Independent, fixed / 19,842 | 15,888 | 15,920 | **15,915 (80.21%)** | 121 / 94 | +0.136 (+0.005 to +0.267) | 16,682 (84.07%) |
| Independent, same edition / 15,998 | 13,815 | 13,845 | **13,856 (86.61%)** | 195 / 154 | +0.256 (+0.018 to +0.499) | 14,087 (88.05%) |
| Adapted, fixed / 19,842 | 16,950 | 16,939 | 16,950 (85.42%) | 72 / 72 | 0.000 (−0.114 to +0.113) | 16,682 (84.07%) |
| Adapted, same edition / 15,998 | 14,423 | 14,402 | 14,409 (90.07%) | 29 / 43 | −0.088 (−0.200 to +0.019) | 14,087 (88.05%) |

The independent reader gained on six works in each setting. Training counts alone supplied most of the benefit. Votes from unpointed reports cost five matches relative to that control with fixed settings. With same-edition calibration both readers assigned those votes zero weight, so they can process a report at a time. Pointed sample votes supplied 11 further independent matches. Vowel-choice-only errors fell from 1,738 to 1,705. Ichkil still led by 231 words, winning seven works. The adapted reader lost 17 on al-Maghāzī and gained three across the remainder. We keep its previous calibration as the stronger overall comparison.

Intervals use 10,000 paired report resamples within works and compare selected votes with the previous reader. They describe the measured reports only. Shared document predictions make reports dependent and the eight works have informed repeated experiments. Small differences near zero deserve caution.

### Where the independent reader still trails

On the same-edition test, the independent reader made 151 fewer placement-only errors than Ichkil but 356 more vowel-choice-only errors and 26 more involving both. Classifying the same errors by letter position gives a second view of that 231-word gap.

| Error location | Independent with votes | Matched Ichkil | Excess errors |
|---|---:|---:|---:|
| Internal letters only | 1,100 | 957 | +143 |
| Ending only | 795 | 783 | +12 |
| Both | 247 | 171 | +76 |

The ending-only difference hides 92 fewer errors on al-Maghāzī and 104 more across the other seven works. Even correcting **every** ending-only error would bring the independent result to 14,651/15,998 (91.58%). Exceeding 95% on this set would require 1,343 net corrections, at least 548 involving internal letters. A fresh reviewed evaluation would still be needed to claim that level of accuracy.

### A separate work by Ibn Qayyim

The [CrispFolio excerpt from Iʿlām al-muwaqqiʿīn](https://huggingface.co/datasets/cstr/crispfolio-sources/blob/7413552d3bfec3a2a940a20c8076929b42942eaf/authors/ibn-qayyim/works/ilam-al-muwaqqiin/tashkeela/ar-vocalized.csv) comes from Taha Zerrouki and Amar Balla’s [Tashkeela v0.3](https://doi.org/10.1016/j.dib.2017.01.011), GPL-2.0-only. The [screen](votes/ilam.json) found 56 normalized keys shared with earlier training or evaluation data. We excluded matching reports and shared eight-word sequences. We took at most one passage of 8–60 words per source row with at least 90% scoreable words. Of 4,638 source words across 29 rows, 1,411 scored in 28 passages. We kept this work out of strength selection and the eight-work totals.

| Iʿlām setting | Independent before → after | Adapted before → after | Matched Ichkil |
|---|---:|---:|---:|
| Fixed / 1,411 | 1,160 → 1,164 (82.49%) | 1,238 → 1,250 (88.59%) | 1,213 (85.97%) |
| Same edition / 1,141 | 972 → 977 (85.63%) | 1,009 → 1,011 (88.61%) | 970 (85.01%) |

The first five passages supplied 270 labels for same-edition calibration. On the other 23, the independent reader led Ichkil by seven words, with a paired interval of −2.39 to +3.52 points. The adapted reader led by 37 words fixed and 41 after calibration. Its paired intervals against Ichkil were +0.35 to +4.63 and +1.60 to +5.55 points. The two rows score different words. This is a new work by the author of al-Ṭuruq, with no independent review of its pointing. Short formulas can recur and prior exposure in upstream training is unknown.

Zero strengths reproduced every previous decoded report. The C++ scores and a separate NumPy calculation agreed exactly at float32 precision across the nine works. Raw mark placement stayed unchanged. Spelling, ranking and edition edits can still affect final placement. Live GGUF inference matched cached decoding for every scored passage of Iʿlām in both modes and both reader families. The table and research weights remain private.

### Do the gains survive a change of sample?

We kept the selected strengths and repeated the [three-block comparison](#changing-the-calibration-sample). Each row measures the same 8,289 words in 213 reports. The [paired results](votes/vote-samples.json) compare each reader with its own offset fit on the same labels.

| Labeled block | Independent before → after | Adapted before → after | Matched Ichkil |
|---|---:|---:|---:|
| First | 7,197 → 7,221 (+24) | 7,482 → 7,483 (+1) | 7,309 |
| Second | 7,227 → 7,217 (−10) | 7,502 → 7,499 (−3) | 7,302 |
| Third | 7,230 → 7,212 (−18) | 7,516 → 7,505 (−11) | 7,285 |
| All three | 7,273 → 7,292 (+19) | 7,584 → 7,580 (−4) | 7,409 |

All eight paired 95% intervals for the change include zero. The independent reader improved on Aḥkām al-Qurʾān with every sample but lost matches on al-Maghāzī every time. The larger same-edition gain above depends on which reports supply the labels and which we score. The decoder remains optional.

## Fitting the GRU to an edition

Can the independent network improve on its own? We kept the recurrent layers, attention blocks and output classifier frozen. The [offline fitter](../../../experiments/README.md#fitting-the-gru-to-a-pointed-sample) can adjust the 384 values for the target source and the 38-by-384 character lookup table. It folds the new source vector into the character table before export. The same C++ code runs the new file without an extra inference pass.

Each [fit](embeddings/embeddings.json) starts from the same independent checkpoint. It takes 12 Adam steps on shuffled batches of at most 32 windows. The loss is cross-entropy over scored letters plus 0.75 times cross-entropy restricted to nonempty marks at marked internal positions. Two squared-distance penalties anchor the source and character weights to their starting values. Training uses the native 128-character window boundaries and midpoint ownership with right padding on short windows. The Q8 reader runs unpadded.

For fixed transfer the two calibration works supply 8,057 labeled words. The embedding optimizer visits 384 of 581 windows under its fixed step budget. The stack fitter uses the full sample. For same-edition use we reserve the first fifth of reports in each work and score only the rest, preserving the earlier partitions. Each fit uses its own sample only. The original Ichkil comparator gets the same labels for spelling and repeated edits.

The [paired comparisons](embeddings/edition-eval.json) measure three uses of the same export.

- **Single GRU** runs just the Q8 model and the usual spelling rules. The starting GRU has no edition-specific corrections.
- **Independent pair** keeps the previous [repeated-word settings](#evidence-from-repeated-words).
- **Adapted reader** keeps the Ichkil-derived base and ranker. It uses the stronger earlier [calibration without votes](#calibrating-the-reader-scores).

For both combinations, “frozen” substitutes the new GRU while keeping the earlier calibration profile. “Refit” recalculates that profile from the same labeled reports using the new GRU scores. The votes and context model stay unchanged.

| Eight works | Original | New embeddings, frozen profile | New embeddings, refitted profile |
|---|---:|---:|---:|
| Single GRU, fixed / 19,842 | 15,303 (77.12%) | 15,510 (78.17%) | — |
| Independent pair, fixed | 15,915 (80.21%) | 15,727 (79.26%) | 15,894 (80.10%) |
| Adapted reader, fixed | 16,950 (85.42%) | 16,794 (84.64%) | 16,792 (84.63%) |
| Single GRU, same edition / 15,998 | 12,375 (77.35%) | 13,106 (81.92%) | — |
| Independent pair, same edition | 13,856 (86.61%) | **13,902 (86.90%)** | 13,895 (86.85%) |
| Adapted reader, same edition | 14,423 (90.16%) | **14,470 (90.45%)** | 14,452 (90.34%) |

**The single Q8 improved on all eight works with same-edition labels.** It corrected 996 words and lost 265. The gain of 731 words was 4.57 points, with a paired 95% interval of +3.92 to +5.24. Errors confined to internal letters fell by 399, ending-only errors by 199 and errors involving both by 133. The fixed version gained 207 words overall but lost 458 on al-Maghāzī. It reduced choice-only errors by 299 while adding 152 placement-only errors.

**The combinations benefited only with same-edition labels.** Freezing the profile improved the independent pair by 46 words (+0.08 to +0.50 points) and the adapted reader by 47 (+0.17 to +0.42). The independent reader trailed equally calibrated Ichkil by 185 words and lost seven works. The adapted reader beat it by 383 words (+1.92 to +2.88 points), including 314 on al-Maghāzī. Across the other seven works the lead was 69. The fixed embedding update cost the combinations 188 and 156 words. Refitting recovered most of the independent loss but still left both fixed results below the previous controls.

| Separate Iʿlām excerpt | Original | New embeddings, frozen profile | New embeddings, refitted profile |
|---|---:|---:|---:|
| Single GRU, fixed / 1,411 | 1,047 | 1,104 | — |
| Independent pair, fixed | 1,164 | 1,135 | 1,145 |
| Adapted reader, fixed | 1,238 | 1,219 | 1,222 |
| Single GRU, same edition / 1,141 | 852 | 901 | — |
| Independent pair, same edition | 977 | 979 | 977 |
| Adapted reader, same edition | 1,009 | 1,010 | 1,009 |

On [Iʿlām](#a-separate-work-by-ibn-qayyim), Ichkil scored 1,213 fixed and 970 after seeing the same 270 labels. The single model gained 57 fixed and 49 locally. With frozen local profiles the two combinations gained just two words and one word. These are exploratory tests on the same nine unreviewed sources. The paired intervals use 10,000 resamples of reports within work. They do not measure variation across new editions, training samples or authors.

For each of ten fits we compared PyTorch scores with both native exports on the original 1,024 probe positions. F32 had maximum absolute error 0.00001574 and changed no top labels. Q8 reached 0.3236 and changed 63 decisions across the ten probes. All reported word comparisons use Q8. Separate score and edit replay agreed with native decoding, and live GGUF inference matched cached output on the Iʿlām excerpt.

The [storage check](embeddings/edition-pack.json) reconstructed the shared and Iʿlām Q8s byte for byte from the original 7,665,056-byte model and a 58,472-byte file per fit. Each file contains a format marker, three digests and 38 × 384 float32 values. Inference still loads the full GGUF. The research checkpoints, per-edition files and pointed samples remain private.

### Calibrating one GGUF in C++

How much of the gain requires changing the weights? The new [native commands](../../../experiments/README.md#calibrating-one-gguf-in-c) fit letter offsets, spelling and repeated edits directly from one model. They require neither a second GGUF nor a context network. The original profiles use 30,472–37,305 bytes across the nine works. Refitted profiles use 30,619–37,499 bytes.

| Single-reader setting | Eight works / 15,998 | Iʿlām / 1,141 |
|---|---:|---:|
| Original Q8 without labels | 12,375 (77.35%) | 852 (74.67%) |
| New embeddings alone | 13,106 (81.92%) | 901 (78.97%) |
| Original Q8 with native profile | 13,440 (84.01%) | 952 (83.44%) |
| New embeddings with original profile | 13,485 (84.29%) | 928 (81.33%) |
| New embeddings with refitted profile | **13,575 (84.85%)** | **954 (83.61%)** |
| Equally calibrated Ichkil | 14,087 (88.05%) | 970 (85.01%) |

The [paired comparisons](embeddings/solo.json) use the same scored suffixes and the same 3,844 and 270 labels as above. Fitting just the C++ profile gained 1,065 matches on the original Q8, improving all eight works (+6.01 to +7.30 points). Updating the embeddings and refitting added 135 matches over that profile (+0.52 to +1.18 points). The change helped six works, tied one and cost five matches on Aḥkām al-Qurʾān. The resulting single model trailed matched Ichkil by 512 words. On Iʿlām the additional gain was only two words (−0.73 to +1.15 points). Reusing the original profile with updated weights lost 24 words there.

On Iʿlām the live wrapper reproduced both profiles byte for byte and matched all three cached output streams. Independent score and edit replay matched every work. The native reader rejected mismatched profile types, wrong cache lengths and nonfinite scores. Keep the optional calibration profiles private.

## Fitting the output layer

The independent GRU chooses a mark from 15 labels using 192 values at each letter. Can those values help a particular edition without changing the recurrent layers? We [fitted the last layer in C++](../../../experiments/README.md#fitting-the-output-layer) and folded the changes into the original Q8. This produces a single 7,665,056-byte model. The correction takes 11,584 bytes to store separately and requires the original training files for export.

The [training probe](output/output-cache.json) reproduced the original logits exactly across 119,949 letter positions. Reconstructing the logits independently from the hidden values gave a maximum absolute error of 0.0000105 and changed no top labels. The deployed layout has only the 15 mark outputs. For the nine main comparisons, the folded GGUF predictions agreed with the separately calculated corrections at every top label, with maximum score difference below 0.000008. The live wrapper reproduced the cached correction on Iʿlām.

### Selecting the penalty

The [penalty search and comparisons](output/output-eval.json) use a separate sample from each edition. We selected the regularization penalty on the two original calibration works alone, using the first fifth of reports in each for fitting and the remaining reports for scoring. The denominator is 6,231 words after 1,826 labels. The strongest penalty wins a tie.

| Work | Original | 1,024 | 256 | 64 | 16 | 4 |
|---|---:|---:|---:|---:|---:|---:|
| Akhlāq ḥamalat al-Qurʾān | 2,101 | 2,220 | 2,281 | 2,343 | 2,386 | 2,406 |
| Kashf al-asrār | 2,348 | 2,520 | 2,575 | 2,596 | 2,628 | 2,663 |
| Total | 4,449 | 4,740 | 4,856 | 4,939 | 5,014 | 5,069 |

Both works preferred 4, the weakest penalty tested. This is a grid boundary. These two works do not establish an optimum for a new edition.

### One model without a profile

We then kept the penalty fixed and adapted the GRU separately to each work. On the [earlier same-edition partitions](#calibrating-one-gguf-in-c), the new Q8 alone corrected 1,486 words and lost 477, improving **every work**. It gained 1,009 matches over the original Q8, from 12,375 to 13,384 of 15,998 (77.35% to **83.66%**). The paired 95% interval was +5.54 to +7.08 points. Placement-only errors fell by 453, choice-only errors by 456 and errors involving both by 100. Compared with [embedding adaptation alone](#fitting-the-gru-to-an-edition), the new model gained 278 words. The previous single GGUF plus a refitted profile still scored 13,575 (84.85%).

On the separate Iʿlām excerpt the same method gained 76 matches over the original GRU, from 852 to 928 of 1,141 words (74.67% to 81.33%). This also improves on the embedding update alone by 27. The same 270 labels were available to all fitted variants.

### Which profile to use

The old standalone profile learns from the original reader’s errors. Applying it unchanged to the updated Q8 cost 516 words against the old profiled reader. Refitting on the same passages used to train the output layer recovered 507. We then tried [cross-fitting](output/crossfit.json). Reports are assigned to three groups in rotation. For each group we train an output correction on the other groups and use it to predict that group. We fit the calibration profile on these predictions, then train the deployed correction using the full sample. The score for each evaluation word still uses only one pass through the GRU.

| Reader | Original GRU | New GRU with original profile | New GRU with refitted profile | New GRU with cross-fitted profile |
|---|---:|---:|---:|---:|
| Single, eight works | 13,440 | 12,924 | 13,431 | 13,367 |
| Independent pair with repeated words, eight works | 13,856 | 13,824 | — | 13,839 |
| Ichkil-derived combination, eight works | 14,423 | 14,456 | — | 14,474 |
| Single, Iʿlām | 952 | 881 | 936 | 927 |
| Independent pair with repeated words, Iʿlām | 977 | 975 | — | 980 |
| Ichkil-derived combination, Iʿlām | 1,009 | 1,014 | — | 1,012 |

The denominators are 15,998 and 1,141 words respectively. The original column uses the original profile. Dashes mark untested combinations. Cross-fitting cost the single model 73 matches and the independent pair 17 against their original profiled scores on the eight works. The strongest single model with a profile still uses fitted embeddings (84.85%). The strongest independent pair also uses fitted embeddings (86.90%).

The Ichkil-derived combination gained 51 matches over the original profiled combination (+0.15 to +0.49 percentage points in a paired 95% report interval). Its **90.47%** is just four words above the earlier embedding result. Against equally calibrated Ichkil (14,087 matches), the gain was 387 words (+1.94 to +2.91 points). Of these, 313 came from al-Maghāzī, leaving 74 across the other seven works. On Iʿlām cross-fitting improved the original combination by three words and trailed the frozen profile by two. The comparison with equally calibrated Ichkil there was 1,012 to 970. No new fixed-setting test was run.

### Sensitivity to the calibration passages

We kept the same 8,289-word suffix and varied which earlier reports supplied labels. The pooled column uses all three blocks. These additional comparisons use the original Q8 hidden values, float32 projection in NumPy and native decoding. The main comparisons above use freshly exported Q8s.

| Exact matches | First | Second | Third | Pooled |
|---|---:|---:|---:|---:|
| Original GRU alone | 6,429 | 6,429 | 6,429 | 6,429 |
| Fitted output alone | 6,980 | 7,016 | 7,013 | 7,085 |
| Original GRU and profile | 6,998 | 6,993 | 6,946 | 7,082 |
| Fitted output and original profile | 6,749 | 6,759 | 6,754 | 6,866 |
| Fitted output and refitted profile | 6,995 | 7,035 | 7,017 | 7,110 |
| Fitted output and cross-fitted profile | 6,956 | 7,005 | 6,981 | 7,078 |
| Equally calibrated Ichkil | 7,309 | 7,302 | 7,285 | 7,409 |

Reusing the single-reader profile after changing the output layer hurt in every block. Cross-fitting changed the original profiled result by −42, +12, +35 and −4 words. All four report intervals included zero. These are repeated development comparisons on unreviewed sources. They cannot establish accuracy on new editions.

The [command-line reproduction](output/cli.json) started from pointed samples and the private original checkpoint. On all nine works the [live test](../../../experiments/test_crossfit_cli.py) reproduced each output correction and adapted profile byte for byte. It exported a fresh GGUF for each work and matched the cached exact-word counts and denominators through the native `--stack` wrapper.

## Fitting embeddings before the output layer

The [two-stage fit](../../../experiments/README.md#fitting-the-embeddings-and-output-in-sequence) first updates the source and character vectors on the pointed sample. It exports a Q8 with those new vectors, extracts the 192 values at the input to the classifier, and trains the 15-way mark classifier on the same reports. Each final GGUF still runs one GRU. A separate profile, where requested, is refitted after the last change to the model.

The [native feature check](dual/dual-cache.json) covered 35 embedding fits. Eleven used the first fifth of each work (two for selection, eight for comparison and Iʿlām separately). The other 24 used the second, third or pooled blocks from the eight works. All nine main evaluation works reproduced the earlier embedding score files byte for byte. Across 359,340 letter positions including repeated passages, reconstructing the classifier scores independently gave a maximum absolute error of 0.0000105 and changed no top labels.

### Selecting the second fit

We used only Akhlāq and Kashf to choose the penalty and the fraction of the output update. For each of the two ways to serve the model, the [selection record](dual/dual-recipe.json) includes the embedding baseline and 12 alternatives. Penalties were 256, 64, 16, 4, 2 and 1, each at half and full strength. We maximized total exact words on the 6,231-word calibration suffix, preferring the unchanged output layer, then the stronger penalty and smaller change on a tie. Neither selection used the scores on the eight other works or Iʿlām.

| Deployment | Embedding fit | Selected second fit | Exact hits before → after |
|---|---|---|---:|
| Single GGUF | Source and letter vectors | Penalty 2, full change | 4,709 → 5,131 |
| GGUF plus refitted profile | Source and letter vectors | Penalty 1, half change | 5,148 → 5,162 |

### Effect on whole words

The [paired comparisons](dual/dual-eval.json) use the same calibration reports and scored suffixes for all variants. The baselines here are the earlier embedding and output fits, each trained separately.

| Single reader | Eight works / 15,998 | Iʿlām / 1,141 |
|---|---:|---:|
| Embeddings | 13,106 | 901 |
| Output | 13,384 | 928 |
| Embeddings then output | 13,431 (83.95%) | 908 (79.58%) |
| Embeddings and refitted profile | **13,575 (84.85%)** | **954 (83.61%)** |
| Embeddings then output and refitted profile | 13,559 (84.75%) | 948 (83.09%) |
| Equally calibrated Ichkil | 14,087 | 970 |

With no separate profile, fitting the embeddings before fitting the output gained 47 words over output fitting alone. It corrected 312 and lost 265. The paired 95% report interval spans −0.03 to +0.60 points, and the gain reversed on Iʿlām (−20). With a profile the extra output fit lost 16 words against the existing embedding baseline (−0.36 to +0.18 points). The strongest single reader with a profile therefore remains the previous embedding fit.

Keeping the same 8,289-word suffix while changing which earlier passages supply the labels gives the following sensitivity check. These supplementary rows use projected scores with native decoding.

| Exact matches | First | Second | Third | Pooled |
|---|---:|---:|---:|---:|
| Output alone | 6,980 | 7,016 | 7,013 | 7,085 |
| Embeddings then output | 6,997 | 7,055 | 7,029 | 7,131 |
| Embeddings and refitted profile | 7,060 | 7,089 | 7,065 | 7,145 |
| Embeddings then output and refitted profile | 7,057 | 7,134 | 7,110 | 7,170 |

### Replaying a fit and retraining

All 18 main exports agreed with the separately projected scores at every top label. Maximum absolute error was 0.00000954. Native decoding matched score replay for every line. An initial live Iʿlām check failed because a fresh embedding fit produced different correction bytes. The follow-up kept the [first-stage checkpoint](../../../experiments/README.md#fitting-the-embeddings-and-output-in-sequence). Reusing it with the original pointed sample reproduced both corrections and the profile byte for byte. The live wrapper reproduced both exact counts.

Retraining from the same five reports changed the first-stage parameters by at most 0.00001988. The single model then changed three lines and scored 906 instead of 908. With a profile one line changed and the count remained 948. Preserve the final files or the original first stage to reproduce the scored variant.

## One fixed GGUF without a target-edition sample

The [fixed comparison](dual/fixed-fit.json) asks what can be gained before a reader supplies any pointed text. The development set has 8,057 words across two works. Each fit used one of those works to predict the other. We compared the original model and the embedding fit with half and full classifier updates at penalties 1,024, 256, 64, 16 and 4, with and without embedding adaptation. We selected by the sum of hits in the two directions and froze the choices before scoring the other works.

| Model | Akhlāq / 4,007 | Kashf / 4,050 | Both / 8,057 |
|---|---:|---:|---:|
| Original | 2,730 | 2,989 | 5,719 |
| Embeddings only | 2,875 | 3,039 | 5,914 |
| Output only, penalty 4 at half strength | 2,858 | 3,133 | **5,991** |
| Embeddings then output, penalty 256 at half strength | 2,891 | 2,998 | 5,889 |

The winning model retains the original embeddings. After selection we used both calibration works for one shared fit, with the same spelling rules as the original GRU. Evaluation includes the whole of each comparison work, including the first fifth used for fitting in the separate same-edition experiments.

| Fixed reader | Eight works / 19,842 | Iʿlām / 1,411 |
|---|---:|---:|
| Original GRU | 15,303 (77.12%) | 1,047 (74.20%) |
| Embeddings only | 15,510 (78.17%) | 1,104 (78.24%) |
| Output only | **15,652 (78.88%)** | **1,147 (81.29%)** |
| Embeddings then output | 15,522 (78.23%) | 1,122 (79.52%) |
| Original Ichkil Q8 | 16,682 (84.07%) | 1,213 (85.97%) |

The output-only update corrected 991 words and lost 642 against the original GRU (+1.09 to +2.43 points in a paired 95% report interval). It gained 142 matches over the earlier embedding fit (+0.32 to +1.13 points). It gained 865 words across seven works and lost **516** on al-Maghāzī, where errors confined to mark choice rose from 561 to 1,069. It still trailed Ichkil by 1,030 overall and 66 on Iʿlām. The two-stage fit gained only 12 matches over embeddings on the eight works (−0.18 to +0.30 points). These results support keeping the original model available. They do not establish transfer to a fresh genre.

### Reproducing the shared embedding baseline

A first attempt stopped because the freshly trained shared embedding did not reproduce the archived scores. In the follow-up, the largest embedding difference was 0.00000696 and the maximum score difference reached 0.06148. Two letter decisions and two decoded lines changed, one on the calibration passages and one on Naṣb al-rāya. We restored the original folded embedding from the archived GGUF, zeroed the extra source vector and verified the result against the saved logits. The restored maximum score error was zero across the calibration and evaluation passages. The fixed comparison uses that verified baseline.

An independent [rebuild](dual/rebuild.json) read the original training files and 200 calibration reports directly. The native fitter reproduced the selected 11,584-byte output correction and the exporter reproduced the entire 7,665,056-byte GGUF byte for byte. The research model remains private.
