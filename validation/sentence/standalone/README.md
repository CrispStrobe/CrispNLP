# Standalone Arabic vowel restoration

[Reproduce the experiments](../../../experiments/README.md#standalone-arabic-restoration) · [Earlier comparison](../README.md#arabic-vocalization)

The standalone system uses [CrispTashkeel Q8](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) and a learned context correction. Neither training nor inference calls Ichkil. Its numbers come from the earlier paired reports. All percentages here require **the complete reference word**, including endings and absence of marks at bare positions on scored words.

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
