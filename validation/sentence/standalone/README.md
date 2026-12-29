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
