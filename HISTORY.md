## 27 December 2026, filtered training and Linux evaluation

The [first main build](https://github.com/CrispStrobe/CrispNLP/actions/runs/52081374612)
failed on a missing integer type. The branch uses unsigned character
conversion. The [first entity build](https://github.com/CrispStrobe/CrispNLP/actions/runs/52083441361)
passed both entity contracts but failed the Latin document check.
[PR 2](https://github.com/CrispStrobe/CrispNLP/pull/2) supplied the
lowercase fix and the new runtime pin. A source download also returned
HTTP 503. Replaying the pinned Git object fallback produced identical
SHA-256 hashes for the Greek TSV and both Hebrew CoNLL-U inputs.

After integrating these changes, all five native comparisons passed.
[Training and evaluation](validation/README.md) record the initial
overlap, the corrected fit and the remaining limits. All eight fitted
layers were byte-reproducible on the same hosted CPU worker.

# Development history

## 27 December 2026

The [initial wrapper](https://github.com/CrispStrobe/CrispNLP/tree/a5d5da2)
uses [CrispEmbed aaa07319](https://github.com/CrispStrobe/CrispEmbed/tree/aaa07319c2e602ce5279d93cc890e6021ba1b510)
and ggml `1954f130d2ba20a40cd026b321edb61603b67906`. It keeps
the five [demo model pins](data/models.tsv) and the original document
serializer. [The training adapters](https://github.com/CrispStrobe/CrispNLP/tree/173dc6f)
extend the pipeline without changing any GGUF. See [training](TRAINING.md)
for splits and exclusions.

[Initial Linux run](https://github.com/CrispStrobe/CrispNLP/actions/runs/52081374612)
and [training run](https://github.com/CrispStrobe/CrispNLP/actions/runs/52081616292)
were queued at the first check. The next workflow requests Linux ARM64.
No linguistic score was inferred from the queue or from the earlier POS audit.

## Entity training follow-up, 27 December 2026

[The component and pipeline scorer](https://github.com/CrispStrobe/CrispNLP/tree/951379970b1aa25a1e25fadc366aa23ef48a48db)
preceded the opt-in BIO decoder. The [hosted check](https://github.com/CrispStrobe/CrispNLP/actions/runs/52082215145)
remained queued for over ten minutes. Static C++17 syntax checks with
`-Wall -Wextra -Werror` passed on the changed sources, source adapters and
contract tests. Shell syntax passed with `bash -n`. The [entity recipe](TRAINING.md#contextual-named-entities)
records the sources and exact span protocol. No runtime score is claimed.

The [ArmanPersoNER corpus](https://github.com/HaniehP/PersianNER/tree/82160588e3f80cb0fb4809208bd28e6b20546b44)
was excluded because its source restricts use to academic research despite
the different [dataset card](https://huggingface.co/datasets/HaniehPoostchi/persian_ner).
MultiCoNER supplies the Persian train and dev examples.

## 27 December 2026, paired morphology audit

[Measured results](validation/accuracy/README.md) cover the split
predictor, Stanza diagnostics and the UD 2.17 overlap screen. Initial
Greek training repeatedly hashed full feature bundles. Interning labels
on [the next revision](https://github.com/CrispStrobe/CrispNLP/commit/3138d9b8a925d1503337359fb8ee3d47e49afc5d)
reproduced both model bytes and every common score report. All four
hosted CPU contracts passed. The native parity script matched all five
languages. A separate combined Hebrew reference run lost its connection
and supplied no scores. The earlier Perseus comparison was rerun on
completed model files after a concurrent rebuild interrupted its audit.

## 27 December 2026, native lemma fallback

[Fixed panel results](validation/lemma/README.md) and [training instructions](TRAINING.md#native-lemma-fallback)
cover the five-fold ranker, lexical sources, whole-document resampling
and gains and losses. The first incremental build needed a CMake
reconfiguration to discover the new test target. All five tests passed
after configuration. The original CLI matched CrispEmbed in all five
languages. The first evaluation used two tables in one file. The
[paired scorer](https://github.com/CrispStrobe/CrispNLP/commit/87a56c5)
instead gives every metric the same columns. New runs reproduced the
ranker digests and lemma counts. The additional Hebrew Wiki fit is
packaged separately. The Hebrew Wiki development panel remains below 95%.

## 27 December 2026, supervised corpus models

Added opt-in POS tagging, corpus training for Latin charters and two
Persian treebanks, Arabic inflection paradigms and an isolated local
verse projection. [Paired development counts](validation/corpora/README.md)
record both gains and losses. The low transfer between Persian sources,
the failed Knesset-only tagger and the initial Arabic suffix failures
limit where these models should be used. The C++ Arabic pattern model
improved the unseen-lemma experiment from 57 to 9,723 correct. The
[training recipe](TRAINING.md#corpus-specific-models) keeps the base
runtime, previous fits and default behavior intact. No new runtime release.

## 27 December 2026, context and agreement

The [native context comparison](validation/context/README.md) holds POS,
lemma and the base runtime fixed. The surface model adds 193 complete
Latin readings. Frozen agreement increases the gain to 286 and wider
context to 339. The compact fit loses 35 relative to wide. The same
methods give mixed results on the other languages. The [training
commands](TRAINING.md#contextual-morphology) reproduce the paired audits
and preserve the previous model files and defaults. Latin wide, Greek
agreement and Hebrew surface are separate optional files. No runtime
release or dataset changes.

## 27 December 2026, joint readings

The first decoder build collided with a runtime token type. Renaming
the internal type and accommodating the PerDT reading inventory allowed
the [C++ model](src/joint.cpp) to run on all five languages. In a trial
parallel preparation two writers shared the Persian exclusion file.
The wrong Seraji digests exposed seven missing exclusions. We discarded
that fit, rebuilt the shared list once, verified PerDT was unchanged,
retrained Seraji and checked all nine Latin and Persian baseline digests.
The [published recipe](scripts/corpora.sh) prepares inputs sequentially.

Full replacement lost 107 complete Latin readings. Applying the new
reading only when POS or lemma differed gained 20 over the fixed context
model. Suffix guesses lost 522 Greek and 166 Arabic readings. See the
[paired results](validation/joint/README.md) for all modes, both Persian
transfer directions and evaluation limits. The joint files are optional.
No runtime release or dataset changes.

## 28 December 2026, choosing complete readings

Trained a pairwise selector and a ranker on predictions from opposing
halves of each screened training set. The [training recipe](TRAINING.md#choosing-among-readings)
fits all corpus layers within each half. The first Latin trial grouped
duplicate sentences and missed the LLCT charter IDs in reference comments.
It gave 15,223 pairwise and 15,220 ranked complete readings. We discarded
those fits, linked whole charters, checked document separation and refitted
both. They reached 15,221 and 15,203 against 15,225 with retagging.

The [first ARM check](https://github.com/CrispStrobe/CrispNLP/actions/runs/52236602528)
reproduced the split sizes, counts of informative choices, all three
pairwise model hashes and the Latin ranker. Both Persian ranker hashes
differed. Relative to the [x86 reports](https://github.com/CrispStrobe/CrispNLP/tree/02d8308e386d0795d4f738b42e81e5d23709573c/validation/selector),
the ARM run got 9,703 instead of 9,704 complete Seraji readings and
12,143 instead of 12,145 on PerDT. The logs do not identify the first
divergent token. The revised ranker uses the discrete joint path and
frozen corpus tags in place of its direct GGUF tag features. A regression
test requires both decisions to see the same sentence as during training.

The [updated comparison](validation/selector/README.md) gains 12
Seraji readings with pairwise selection and three with ranking.
The revised ranker gains one PerDT reading and loses 15 Latin readings.
Only the Seraji pairwise selector joins the UD archive. The existing
GGUFs, pipeline defaults and corpora are unchanged. No runtime release.

## 28 December 2026, Greek and Hebrew paradigms

The earlier [joint decoder](validation/joint/README.md) got 1,250 of
2,418 Greek fallback readings right. The [conditional feature model](validation/paradigm/README.md)
uses the predicted lemma and the original spelling. It adds 166 complete
readings on those targets and another 120 on known spellings when
applied to all eligible words. Correct verb readings increase by 181.

On Hebrew the broader mode loses five complete readings on Knesset
and gains one on Wiki. Limiting changes to unseen spellings gains four
and eleven respectively, with three fewer exact Knesset feature bundles.
The [training recipe](TRAINING.md#morphology-from-the-predicted-lemma)
keeps the previous fits, runtime pin and default analysis intact.
Both new files are optional and follow their source archives. No
runtime release or dataset changes.

## Arabic news and cross-language morphology

Starting from [eb908f9](https://github.com/CrispStrobe/CrispNLP/tree/eb908f9),
[88e06fd](https://github.com/CrispStrobe/CrispNLP/tree/88e06fd) added
separate Arabic word and headword vowel cues and a standalone paired
audit. [982e7d0](https://github.com/CrispStrobe/CrispNLP/tree/982e7d0)
added a fold-trained option for vocalized headwords and reproduced
the initial news results. All 11 native tests passed on the remote
CPU, including active and passive forms with the same consonants.

The [news comparison](validation/padt/README.md) gained 923 complete
readings over the GGUF starting point. The fitted POS model lost 35
before joint decoding. The strongest run used GGUF tags, vocalized
lemmas, full joint decoding and a feature pass on all eligible words.
Only aggregate reports, code, credits and digests are published for
PADT. The [research recipe](TRAINING.md#arabic-news) remains separate
from the workflow.

On [other development panels](validation/inflections/README.md)
the feature pass gained 17 complete readings on Seraji and 37 on
PerDT. Isolated Arabic forms gained 116 but lost 154 exact bundles.
Their model remains optional. Latin gained four on unseen spellings
but lost 23 bundles. Keep its earlier fit in the download. No default
analysis, runtime pin, release or source dataset changes.

## Arabic and Hebrew clitic expansion

From [61663b0](https://github.com/CrispStrobe/CrispNLP/tree/61663b0),
the [C++ clitic trainer](TRAINING.md#arabic-and-hebrew-clitics) learns
ordered words under printed tokens. It preserves the surface analysis
and exports optional JSON word records and expanded CoNLL-U.
All twelve native tests passed on the remote CPU. The [reports](validation/clitics/README.md)
include three iterations and split, lookup and reading counts.
The final exact split F1 reaches 95.02% on Arabic PADT, 95.45% on
Hebrew Knesset and 95.25% on Hebrew Wiki. Complete component readings
remain below 86%. More permissive rules and word position information
also lost 44 Arabic single-word readings relative to the second run.
This is development evidence only. Keep the existing defaults,
runtime pin and PADT distribution exclusion.

## Arabic and Hebrew readings on fixed expansions

Starting from [f13f3af](https://github.com/CrispStrobe/CrispNLP/tree/f13f3af),
the optional [C++ word model](TRAINING.md#word-readings) adds POS
and lemma backoff plus agreement features on predicted component
sequences. The [paired audits](validation/words/README.md) preserve
the initial results, two alternatives and the selected policy.
All 13 tests passed on a hosted x86 CPU. The selected full mode
gained 1,104 complete readings on Arabic PADT, 61 on Hebrew Knesset
and 66 on Hebrew Wiki. The gains include 165, 26 and 29 readings
inside reference ranges. Arabic lost 80 readings tagged X. No panel
cleared 95% for complete readings. The default analysis, source data,
runtime pin and release are unchanged. Only the Hebrew weights enter
the separate Wiki archive.

## Arabic case correction and Hebrew and Arabic peer review

From [955a354](https://github.com/CrispStrobe/CrispNLP/tree/955a354),
the [C++ comparison](TRAINING.md#comparing-word-readings) exports
predicted forms, enforces exact alignment and lists disagreements.
The [reports](validation/peer/README.md) include full and screened
runs with a frozen external reference. Four overlapping PADT
development passages were excluded from peer evaluation. The
Knesset model shared 258 of 268 passages with the Knesset panel
under the public training proxy. The screened Hebrew comparison
uses the Wiki model on both panels.

The Arabic case experiment gains 172 complete readings on the
full PADT panel and the same number on the screened panel. Full
case accuracy rises from 88.05% to 89.26%. Preserving predicted
numerals recovers seven net readings over the first experiment.
Requiring agreement across both passes costs 24. All 14 native
tests passed on a hosted x86 CPU. The default pipeline and runtime
pin are unchanged. PADT files, reference predictions and model
weights remain outside the public artifacts.

## 29 December 2026, sentence models and CrispFolio inputs

The [five language experiments](validation/sentence/README.md) include native decoded scores on supplied words, the Greek and Arabic fallback comparisons and two panels of Arabic vocalization. A separate training dictionary improved joint readings for all five experimental models, most strongly on Arabic PADT (+2,918). The new optional inflection pack only supplies candidates after the primary lookup misses. On the existing lemma panel the Greek fallback added eleven exact lemmas and two joint readings. The Arabic fallback lost nine exact lemmas. Defaults are unchanged.

On the 66 Arabic reports even a perfect choice per letter between both published systems would leave 107 more words to reach 95%. A fitted selector favored the al-Kāfī readers, while applying it to Kāmil reduced exact accuracy. The [recipe](experiments/README.md) includes the native reader-specific comparison and quantization checks. Keep the two works separate in subsequent evaluation.

## 29 December 2026, standalone Arabic restoration

The [context and spelling models](validation/sentence/standalone/README.md) trained on 1,981,586 screened word readings. On 259 reports the native pilot matched 17,451 words, context correction reached 17,945 and adding spelling patterns reached 18,059. The final combination gained 608 whole words over the pilot, including 1,336 corrections and 728 regressions. Ichkil remained ahead by 1,424. Both corrections are optional research programs. The neural base in these comparisons remains the published pilot.

## 29 December 2026, Arabic passage screening and neural correction

[Removing only overlapping spans and training a C++ network](validation/sentence/standalone/README.md#c-neural-classifier) raised exact words on 259 reports from 18,059 to 18,398 out of 21,601. The screening change accounted for 264 additional hits, followed by 75 from the neural classifier. The three al-Kāfī books together gained 23 over Ichkil. Kāmil remained 1,108 behind. The neural classifier is an optional additional component. The recurrent base and production defaults are unchanged.

## 29 December 2026, Arabic word context and complete readings

A [word encoder and optional second pass](validation/sentence/standalone/README.md#complete-readings) raised the standalone score on 259 reports from 18,398 to 18,565 and then to 18,639 of 21,601 exact words. The first ranking prototype grouped some predicted integer endings differently from the corpus labels. We discarded its scores, standardized the integer representation and fitted the ranking model on the new word encoder. The native and reference second passes agreed on 28,310 scored words. The explicit lām-alif spelling option improved Kāmil and hurt al-Kāfī, so it remains off by default. The experiments retain the published Q8 recurrent base.

## 29 December 2026, compact Arabic recurrent pair

The [new Q8 base](validation/sentence/standalone/README.md#recurrent-base-comparison) won development selection but using it alone lost 463 words against the pilot on the 259 reports. Fine-tuning the original pilot lost 1,431. Combining the original pilot’s mark placement with the fresh model’s vowel choices reached [19,084/21,601 exact words](validation/sentence/standalone/README.md#compact-two-pass-model), up 445 from the larger ranker and 399 behind Ichkil. The combined command reproduced both separate passes byte for byte. The optional spelling rule lost 26 words overall. The two-file research model leaves production defaults unchanged.

## 29 December 2026, compact spelling and held-out volumes

[Testing compact score combinations](validation/sentence/standalone/README.md#vowel-choice-and-spelling) found that the best development weight lost three exact words on 259 reports. The optional spelling convention gained 89 words with unchanged weights, reaching 19,173/21,601. The [two original test volumes](validation/sentence/standalone/README.md#held-out-volumes) reproduced the original pilot’s 82,382 hits. The compact model reached 90,430 and the spelling option reached 90,692 of 146,206. Placement mismatches affected 39,681 missed words before applying that option.

## 29 December 2026, learning Arabic mark placement

The [optional placement classifier](validation/sentence/standalone/README.md#learned-placement) gained 1,428 exact words on the two ʿUyūn volumes. On the 259 development reports al-Kāfī gained 102 and Kāmil lost 400. We kept placement opt-in. The native tree scores matched the training implementation on 726,885 letters. The comparison uses the original compact models with vowel spelling on both sides.

The separate [weighted reviser](validation/sentence/standalone/README.md#weighted-vowel-training) improved native development agreement by 19 words. It corrected 220 and lost 220 on the 259 reports, so the original compact pair remains in use.

## 29 December 2026, Arabic edition profiles

The [native edition fitter](validation/sentence/standalone/README.md#edition-calibration) used disjoint calibration reports to improve compact spelling from 19,173 to 19,298 exact words on 21,601 development words. Recovering nonoverlapping fragments raised the follow-up to 19,320 with 5,309 words of same-edition supervision. A single Kāmil calibration report cost 400 words. Profiles remain optional. The follow-up reproduced the first report, checked native predictions against score replay and measured [short-batch CPU cost](validation/sentence/standalone/README.md#compact-cpu-cost).

## 29 December 2026, Arabic vowel scoring and calibration stability

The [vowel scorer](validation/sentence/standalone/README.md#rescoring-vowel-choices) gained 13 development words but lost 54 on the 259 reports. Revising only endings lost 12. The two hosted runs reproduced the first scorer and the native output agreed with the evaluator. We kept compact spelling as the reference for uncalibrated use.

Across [1,245 calibration subsets](validation/sentence/standalone/README.md#sensitivity-to-calibration-reports), requiring placement to win after any single report was removed reduced harmful switches on Kāmil and lost useful switches on al-Kāfī. The optional `fit-stable` command preserves the existing profile format. One disjoint report with no usable labels was excluded from subset enumeration after the first run rejected the empty sample.

## 29 December 2026, attention on a frozen Arabic encoder

The [attention experiment](validation/sentence/standalone/README.md#recurrent-model-with-attention) trained two four-head blocks on a Colab T4. The first run selected zero residual scales. We then evaluated active attention checkpoints with two training window schemes. The overlapping-window model gained 43 exact words on 21,601 as a single file and lost nine when used as the reviser. The padded model gained two alone and lost 16 as the reviser. Native F32 decisions matched the reference on 27,873 scored positions for both trained checkpoints. A second hosted CPU run checked the two-pass comparison. The original compact models remain in use.

## 29 December 2026, joint Arabic training and mark placement

The [pilot-guided network](validation/sentence/standalone/README.md#joint-training-and-mark-placement) gained 2,175 exact words on 21,601 as a single Q8 file. Joint training with the original targets lost 16. Fitting only the bare logit gained 1,974. The first bare-logit export check compared Q8 with a float tolerance. The repeat reproduced the same file and separated F32 conversion from quantization. All three native F32 models matched the training implementation on 27,873 letter decisions each.

The [single-file spelling comparison](validation/sentence/standalone/README.md#single-file-with-vowel-spelling) reached 19,209 exact words on 259 reports. It beat the compact pair by 36 overall, losing 13 on al-Kāfī. Using the guided model as the second pass lost 65. The original pair remains the default. These reports come from the Colab T4 runs and the native C++ executable. Only aggregate results are published.

## 29 December 2026, mixed Arabic supervision and optional final fatḥatan

In [three Colab T4 runs](validation/sentence/standalone/README.md#mixing-placement-supervision-inside-words), restoring the corpus endings cost 263 or 268 exact words on 21,601. Keeping pilot-guided endings and mixing the internal labels gained 17. A paired interval across reports includes zero. [Two CPU repeats](validation/sentence/standalone/README.md#repeat-training-on-hosted-cpu) confirmed the large benefit of pilot guidance but selected different checkpoints. Their raw scores varied by more than the gain from the mixture. The CPU repeats have no single-file spelling evaluation.

The [optional C++ rule](validation/sentence/standalone/README.md#optional-fatḥatan-on-final-alif) gave the mixed model 19,250 exact words, up 24 from standard spelling. Applying the second choice without checking for wāw lost 10 on this model. Native text matched the independent spelling replay for both models. The hosted connection dropped during the last comparison. The completed reports and final log were recovered and checked before releasing the runtime. No default was changed.

## 29 December 2026, conditional Arabic vowel training

On Colab T4, [two matched comparisons](validation/sentence/standalone/README.md#choosing-among-nonempty-marks) gained 14 and 25 exact words on 21,601 with optional spelling. Holding the rendered positions fixed retained gains of 13 and 22. Perfect selection between the top two marks with those positions would still miss 95%. Neither paired interval excluded zero. The [CPU spelling replay and checkpoint average](validation/sentence/standalone/README.md#cpu-spelling-and-checkpoint-averaging) gave 19,275 and 19,273 exact words respectively. The second conditional seed tied the CPU file. The hosted C++ build and synthetic tests passed. We recovered from interrupted hosted connections, checked the completed paired totals and preserved the Q8 files privately. No default changed.

## 29 December 2026, Arabic contextual ranking

[Two screened folds](validation/sentence/standalone/README.md#contextual-ranking-with-one-q8-model) produced 317,726 training words for the C++ contextual ranker. Predicting placement across editions introduced thousands of errors, mostly on alif. Guiding the training targets reduced the joint deficit from 2,838 words to 85. Development selection disabled placement in both fits. The two selected models lost six and two exact words relative to 19,275/21,601. The C++ output matched score replay on all four panels. We recovered completed fold outputs after a hosted connection interruption, kept all weights private and retained the previous default.

## 29 December 2026, Arabic domain adaptation

We [adapted Ichkil 0.3.0](validation/sentence/standalone/README.md#arabic-domain-adaptation) on 400,941 screened words. With identical C++ spelling, the classifier gained one word and the full Q8 gained 134 over 19,782/21,601 for Ichkil. The full model also gained 154 words raw. We recovered a stalled model transfer and verified the exported digest before scoring. The [protected sample](validation/sentence/standalone/README.md#transfer-to-two-protected-volumes) gained 29/16,217 with identical spelling and an interval crossing zero. Distillation into the smaller model lost 416/21,601. We preserved all three Q8 files with training metadata and the upstream notice privately. No default changed.

## 30 December 2026, student vowel choices and full-volume transfer

Two [15-label students](validation/sentence/standalone/README.md#distilling-vowel-choices) learned conditional vowel distributions while retaining the starting probability of leaving a letter bare in the targets. Adding seven screened Hadith API collections brought coverage to 2,266,466 words. The wider Q8 gained 51 words on development and lost 63 on the 259 reports. The domain Q8 lost 166 there. Fixing positions and testing intermediate weights did not yield a stronger replacement. Native F32 decisions matched on both export probes. We retained the two Q8 files privately and kept the existing defaults.

A separate [complete comparison](validation/sentence/standalone/README.md#complete-protected-volumes) reproduced every earlier sample aggregate and added 834 reports. On 146,206 words the frozen adaptation gained 214 raw and 98 under matched spelling. The latter interval included zero. Both volumes remained outside model selection.

## 30 December 2026, ranking complete Arabic readings

[Whole-word ranking](validation/sentence/standalone/README.md#ranking-complete-readings-from-three-vowel-choices) selected from up to 12 complete readings using contextual counts from 2,266,466 screened words. The independent model gained 61 exact words on the 259 reports, with a paired interval above zero. The [adapted reader](validation/sentence/standalone/README.md#ranking-the-adapted-reader) gained five with an interval crossing zero. Native outputs matched score replay for both models. Hosted CPU tests verified both spelling baselines, candidate order, malformed inputs and count overflow. Packing reduced the independent auxiliary files from 41,255,648 to 13,072,281 bytes with exact count and coefficient parity. A separate build reproduced the binary and the report byte for byte. The model files remain private and the command is opt-in.

## 30 December 2026, costs for internal vowels and word endings

[Separate costs and pruning](validation/sentence/standalone/README.md#smaller-tables-and-separate-edit-costs) used five development folds and the same two Q8 checkpoints. The independent full table gained 13 exact words on the 259 familiar reports, split into +25 on *Kāmil* and −12 on *al-Kāfī*. The adapted full table broke even. Both intervals crossed zero. Pruning reduced the independent auxiliary file by 79.6% and cost 29 words against the previous ranker. Linux CPU runs checked native output against score replay, measured three decodes per configuration and tested the count threshold, overflow and separate edit penalties. We kept both single-file defaults.

A [direct native comparison](validation/sentence/standalone/README.md#direct-comparison-with-ichkil) against original Ichkil on 21,601 words put the independent full ranker 433 words behind and the adapted full ranker 139 ahead. The independent model gained 74 words against its single-file baseline. Both gaps against original Ichkil were concentrated in *Kāmil*. The two protected volumes remained outside this run.

## 30 December 2026, neural context for competing readings

[Training on 1,429,086 ambiguous examples](validation/sentence/standalone/README.md#learning-context-for-competing-readings) added a native optional contextual term to the full word ranker. The independent model reached 19,359/21,601. The ten-word gain was confined to *Kāmil* and its interval touched zero. The adapted reader selected zero weight. A diagnostic at 0.5 lost 15 words. Native output matched the independent replay on every line for both checkpoints, with maximum score difference below 0.000005. Hosted CPU tests checked serialization, malformed input, lexical support, boundaries and both prior decoders.

The [error audit](validation/sentence/standalone/README.md#limits-of-the-context-correction) found that 644 independent reference readings differed in placement, 135 needed a mark outside the top three and 73 fell outside the 12 retained sequences. Fixed scores blocked 833 more. Under the existing support rule even arbitrary context scores cannot reach 95% for either model. We kept both single-file defaults.

## 30 December 2026, shared patterns for rare Arabic readings

[Shared letter patterns](validation/sentence/standalone/README.md#shared-letter-patterns-for-rare-readings) learned from 6,997,220 marks and recovered 136 of the 833 independent model errors blocked by the previous support rule. Across 21,601 words the full independent ranker corrected 167 words and lost 136, moving from 89.62% to 89.76%. The paired interval touched both sides of zero. It also gained 30 words on the initial 66 reports and three on seven additional reports. The adapted model selected zero on both groups. Its diagnostic lost one word. Both model packages passed native output replay and serialization checks on hosted CPUs. The GGUF defaults remain unchanged.

A [compact run without the count table](validation/sentence/standalone/README.md#mark-network-without-a-count-table) reached 19,351 exact words with 9,774,960 bytes of model files. The full pair used 25,215,861 bytes. Relative to the independent Q8 alone they gained 76 and 115 words respectively. A fresh hosted build reproduced full predictions and verified the compact native outputs. The accompanying timings include startup and model loading.

## 30 December 2026, confidence checks on Arabic edits

[Threshold selection](validation/sentence/standalone/README.md#checking-confidence-before-a-vowel-edit) compared accepting every edit, five score margins and three logistic cutoffs. The full model's development winner protected 39 previously correct readings and discarded 58 corrections on the 259 reports. The compact winner protected 17 and discarded 20. Both remained experimental. Native decisions, confidence inputs, scores and final lines matched independent replay. The hosted regression tests covered disagreement labels, ties, rejected edits, invalid coefficients and the previous ranker formats.

A [joint fit of all 52 coefficients](validation/sentence/standalone/README.md#fitting-the-pattern-and-context-scores-together) used 6,779 development examples. Development selected the original coefficients. The complete refit improved conditional log loss from 0.2267 to 0.1953 on the main reports but lost nine exact words. Native replay and independent aggregate checks passed. We retained the previous full and compact models.

## 30 December 2026, transfer to history and prayers

The [Tashkeela study](validation/sentence/standalone/README.md#transfer-to-two-tashkeela-works) screened 305,684 additional training words, protecting two complete works before sampling 8,048 evaluation words. With equal training budgets, the mixture gained 19 exact words over replay on the new samples. The unchanged compact network won development and both new fits regressed on the 259 reports. The adapted reader with the selected table beat original Ichkil by 44 words on prayers and lost 59 on history. Their combined interval included zero. Normalization alone moved the two works in opposite directions. Native reader, word beam, context and shared-pattern tests passed. The two evaluation jobs agreed on the matched reader comparison. No default changed.

## 30 December 2026, joint Arabic placement and vowel choice

The [independent decoder](validation/sentence/standalone/README.md#joint-letter-scores-for-the-independent-decoder) now accepts an optional 15-label network trained on 2,572,150 words. Development selected vowel choice only alongside Q8 and neither adjustment alongside the full ranker. The unranked option gained 47 exact words on 21,601 familiar words. [Calibration on two Tashkeela works](validation/sentence/standalone/README.md#matching-the-tashkeela-source-convention) selected both adjustments. On 6,949 words from two additional authors the combined model gained 319 over Q8 and trailed Ichkil by 196. It regressed on the earlier prayers. We kept both profiles optional. Native decoder, pattern, context, word beam, malformed file and score replay checks passed on hosted CPU. Private research weights and texts remain outside Git.

## 30 December 2026, automatic calibration of joint Arabic decoding

The [C++ profile fitter](experiments/README.md#fitting-the-joint-decoder-to-a-pointed-sample) selects spelling and two score weights, then learns repeated word, stem and letter edits. On [eight Tashkeela works](validation/sentence/standalone/README.md#fixed-and-same-edition-joint-profiles) the shared profile improved independent Q8 by 501 words on 19,842. The adapted reader led raw Ichkil by 60. With 3,844 disjoint same-edition labels, independent accuracy rose from 78.32% to 82.17% on 15,998 remaining words. The adapted reader led equally calibrated Ichkil by 25 words, winning four works and losing four. The automatic spelling comparison followed inspection of the first results. Hosted CPU regression, profile replay and aggregate checks passed. No default changed.

## 30 December 2026, expanded Arabic letter training

The [expanded study](validation/sentence/standalone/README.md#expanding-the-tashkeela-training-sample) increased screened Tashkeela training from 305,684 to 852,025 words. Both decoders chose the [new C++ two-network average](experiments/README.md#training-on-the-expanded-tashkeela-sample). Across eight previously measured works, fixed independent Q8 gained 73 words and the adapted reader gained 49. The adapted reader led original Ichkil by 109 words out of 19,842 and equally calibrated Ichkil by 78 out of 15,998. The independent model still trailed on every work. Native regression tests, score and output replay, export checks and aggregate reconciliation passed. No default changed.

## 31 December 2026, Arabic word sequence context

The [bidirectional word model](experiments/README.md#training-a-word-sequence-scorer) trained on all 3,118,491 words beat the shorter source-balanced run on calibration. Combining it with both earlier letter networks [improved fixed independent and adapted accuracy](validation/sentence/standalone/README.md#word-sequence-context) by 81 and 91 words. Replacing the pair lost 33 and 34. The fixed adapted reader beat original Ichkil by 200/19,842 words, winning six works. With equal calibration 221 of its 223 extra matches came from al-Maghāzī. The independent reader reached 79.19% fixed and 83.32% with calibration. Hosted C++ regressions, score probes, output replay, export checks and aggregate reconciliation passed. No default changed.

## 31 December 2026, separate Arabic ending weights

The optional [native profile search](experiments/README.md#fitting-word-endings-separately) kept the original spelling policy and selected separate score weights for word endings and internal letters. On [eight development works](validation/sentence/standalone/README.md#separate-word-ending-weights) the fixed independent result stayed at 15,713/19,842. The adapted reader improved by 13 fixed words and 17 with edition calibration. Its fixed lead over Ichkil was 213 words. Its 240-word calibrated lead included 243 on al-Maghāzī alone. Hosted checks covered earlier and split profiles, malformed inputs, replay and exact calibration counts. The first reporting run stopped on tuple versus JSON list equality. Normalizing the representation preserved the original profile checks. No default changed.

## 31 December 2026, independent Arabic GRU and paired inference

The [source-conditioned GRU](experiments/README.md#training-a-source-conditioned-gru) trained on 3,118,491 screened words. Four more target-only epochs failed to improve epoch eight. The GRU alone gained 245 words over the previous Q8 alone. Replacing the base under the combined scorer lost 357. [Averaging both readers in C++](validation/sentence/standalone/README.md#source-conditioned-gru) gained 170 exact words across eight fixed wins and 251 with calibration, reaching 80.05% and 84.89%. Ichkil still led by 799 and 507 words. Native F32 reproduced all probe decisions. Q8 lost two raw calibration matches. Hosted regressions, malformed profiles, wrapper parity, score replay and aggregate checks passed. No default changed.

## 31 December 2026, reader calibration across eight Arabic works

The [native calibration commands](experiments/README.md#calibrating-the-reader-scores) learn separate model weights for placement and vowel choice. The [fixed adapted fit](validation/sentence/standalone/README.md#calibrating-the-reader-scores) gained 55 words, beating Ichkil by 268. The fixed independent gain of five was uncertain. Letter offsets transferred poorly across books. Using them for vowel choice only recovered some of the loss. With samples from the target editions the full offsets gained 235 independent and 96 adapted words. The adapted system led equally calibrated Ichkil by 336 words, including 288 on al-Maghāzī. It also led on a [common test suffix](validation/sentence/standalone/README.md#changing-the-calibration-sample) with three different samples. The first Python replay converted labels to digits twice. Removing the duplicate conversion restored the comparison. Two hosted runs reproduced both initial variants and all sample results. Native regressions, malformed input checks, wrapper, score replay and aggregate reconciliation passed. No defaults or published weights changed.

## 31 December 2026, repeated Arabic words and a separate excerpt

The [optional C++ decoder](experiments/README.md#using-other-occurrences-of-a-word) learned a 10,691,238-byte table from the GRU split. The [paired evaluation](validation/sentence/standalone/README.md#evidence-from-repeated-words) selected strengths on the original two calibration works. The independent reader gained 27 fixed and 41 same-edition matches. It still trailed Ichkil by 767 and 231. The adapted reader tied its fixed baseline and lost 14 with calibration. Fixed training counts alone added 32 independent matches. Unpointed document votes cost five of those. Neither same-edition profile used document votes, so we added streaming for profiles without them. On the [Iʿlām excerpt](validation/sentence/standalone/README.md#a-separate-work-by-ibn-qayyim) the fixed independent reader trailed Ichkil by 49 and the adapted reader led by 37. The excerpt lacks independent review. No default or distributed weights changed.

A second hosted build reproduced the nine-work result byte for byte after the streaming change. All eight native checks, shell argument checks and aggregate reconciliation passed. On the [common suffix](validation/sentence/standalone/README.md#do-the-gains-survive-a-change-of-sample), changing the calibration block produced independent changes of +24, −10 and −18 matches. Pooling added 19. All intervals included zero.

## 31 December 2026, single-reader calibration and edition embeddings

The [C++ single-reader profile](experiments/README.md#calibrating-one-gguf-in-c) gained 1,065 exact words on the original Q8 and improved all eight works. [CPU fitting of the source and character vectors](validation/sentence/standalone/README.md#fitting-the-gru-to-an-edition) gained 731 alone. Combining the embedding update with a refitted profile reached 13,575/15,998 (84.85%), 135 above native calibration alone. The extra gain on Iʿlām was two. The independent pair reached 86.90% and the Ichkil-derived combination reached 90.45% with their original edition profiles. Shared embeddings hurt fixed transfer for both combinations. The hosted checks covered ten F32 and Q8 exports, live C++ decoding and profile fitting, score and edit replay, malformed data, native regressions and two lossless 58,472-byte edition files. These are development results. No public weights or defaults changed.

## 1 January 2027, Arabic output fitting and held-out calibration

The [native output fitter](validation/sentence/standalone/README.md#fitting-the-output-layer) improved the standalone GRU from 12,375 to 13,384 of 15,998 words across eight same-edition wins without a profile. Its correction occupies 11,584 bytes. Reusing the old single-reader profile cost 516 matches compared with the original profiled reader. Neither refitting nor cross-fitting beat the previous best standalone profile. The Ichkil-derived combination reached 14,474 with cross-fitting, just four above the embedding comparison. The best independent pair remained at 13,902 against 14,087 for equally calibrated Ichkil.

Hosted CPU checks covered 119,949 probe rows, nine folded exports, malformed data, objective gradients, native regressions and disjoint calibration blocks. The [live command-line test](validation/sentence/standalone/output/cli.json) reproduced all nine adapted profiles, corrections and scores. The weights and samples remain private. No defaults or published weights changed.

## 1 January 2027, fixed and edition-specific GRU output fitting

On two development works, training on one and scoring the other selected a half-strength output correction at penalty 4. The [fixed GGUF](validation/sentence/standalone/README.md#one-fixed-gguf-without-a-target-edition-sample) improved the original by 349 exact words on 19,842 words and by 100 on Iʿlām. It lost 516 words on al-Maghāzī. A separate native fit and export reproduced the model byte for byte. A first comparison rejected a different shared embedding fit. Restoring the archived GGUF embedding reproduced the baseline scores exactly.

The [two-stage fit](validation/sentence/standalone/README.md#fitting-embeddings-before-the-output-layer) gained 47 matches over the previous single GGUF without a profile, with a paired interval spanning zero. It lost 16 against the strongest profiled model. Hosted CPU tests covered 35 first-stage fits, 18 final exports, malformed recipes, repeated samples and the wrapper. A fresh Iʿlām fit changed correction bytes and failed the first replay check. We added checkpoint reuse, verified exact reproduction from that checkpoint and reported the separate fresh-fit variation. All measurements remain development comparisons. No default or public weight changed.
