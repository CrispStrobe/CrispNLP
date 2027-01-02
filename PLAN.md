# Open work

## Acceptance criteria

Track each language, period and task separately. For a claim above 95%, require a fresh reviewed panel and a lower 95% confidence bound above the target, resampling whole documents. Preserve all abstentions and boundary misses in the denominator. Report coverage and the number of independent documents. Keep these development panels separate from final evaluation.

- Score token boundaries and complete typed entity spans with F1. Score explicit lemmas, UPOS, exact bundles and joint readings separately. For parsing report attachment with both the head and label correct. Publish both surface and fully segmented word results before claiming UD comparability.
- Keep whole works, parallel passages and editions together. Reserve authors and genres before training. Split Koine from classical Greek, biblical from modern Hebrew, and classical from modern Arabic. Include historical Latin and Persian outside familiar treebanks.

## Native models

- Test the [shared output correction](validation/sentence/standalone/README.md#one-fixed-gguf-without-a-target-edition-sample) on independently reviewed works. Diagnose the 508 additional mark-choice errors on al-Maghāzī. Try a conservative update for uncertain readings, select it on training works alone and report regressions by work. Keep both existing shared and same-edition comparisons out of model selection.

- Compare [native single-reader calibration](validation/sentence/standalone/README.md#calibrating-one-gguf-in-c) with embedding adaptation on disjoint sample blocks and reviewed editions. Hold out the same reports for every method. Check whether an out-of-sample profile fit reduces lost matches on Aḥkām al-Qurʾān and whether embedding changes preserve placement across editions. Track the 512-word gap to matched Ichkil and the size of each per-edition file.

- Distill the [independent Q8 pair](validation/sentence/standalone/README.md#source-conditioned-gru) into one reader using training works alone. Preserve the previous placement decision as a candidate. Compare exact words and the 2,836 remaining mark-choice errors against the frozen pair, then measure size and runtime on the same inputs.

- Compare the full and source-balanced [sequence scorers](validation/sentence/standalone/README.md#how-much-the-context-model-adds) at equal training budgets. Reserve new calibration works and test whether the small [ending gains](validation/sentence/standalone/README.md#separate-word-ending-weights) survive changes in edition. Report internal readings lost and supplied endings recovered.

- Validate [Arabic reader calibration](validation/sentence/standalone/README.md#calibrating-the-reader-scores) on independently proofread editions. Freeze weights-only transfer and same-edition letter offsets before evaluation. Compare with matched Ichkil and report the lead outside al-Maghāzī. Test whether syntactic context reduces the 1,705 independent vowel-choice errors remaining after [training and sample counts](validation/sentence/standalone/README.md#evidence-from-repeated-words). Compare with the training-only control and track lost matches. Keep the eight development works and the Iʿlām excerpt separate from any new test.

- Test the [frozen Arabic adaptation](validation/sentence/standalone/README.md#arabic-domain-adaptation) against matched Ichkil on an independently reviewed work. Annotate intended bare letters and missing annotations separately. Measure placement and mark choice before selecting an edition policy. Keep both ʿUyūn volumes out of model selection. Test whether a separate placement decision preserves improvements in vowel choice across editions. Compare with the [complete volume results](validation/sentence/standalone/README.md#complete-protected-volumes).

- Evaluate the [fixed costs for internal vowels and endings](validation/sentence/standalone/README.md#smaller-tables-and-separate-edit-costs) on separately reviewed works. Test whether [shared mark patterns](validation/sentence/standalone/README.md#scores-by-training-support) transfer across pointing conventions. Use held-out training works to estimate the reliability of edits on low-frequency readings. Compare that estimate with the [development thresholds](validation/sentence/standalone/README.md#rejected-edits) across works, reporting correct words protected and corrections lost. Keep the 259 reports out of model selection.

- Train Arabic predictors with the same architecture and placement policy as the deployed conditional model in every fold. Keep whole volumes separate and balance pointing conventions across training folds. Compare their bare-label margins and alif transitions with the [two-work transfer experiment](validation/sentence/standalone/README.md#why-placement-failed) before fitting another reranker. Require gains on an independent edition before changing defaults.

- Evaluate [Arabic edition calibration](validation/sentence/standalone/README.md#sensitivity-to-calibration-reports) on new works with disjoint calibration and evaluation passages. Report the amount of supervision. Test whether edits supported by multiple reports transfer more reliably. Separate incomplete annotations from intended bare positions. Keep the al-Ṭūsī control outside all selection.

- Verify the [sentence models](validation/sentence/README.md) with predicted boundaries, held-out works and the same annotation rules as the existing pipeline. Test the Greek dictionary fallback on a second work. Evaluate the Arabic selector on an unseen edition and add candidate readings beyond the two Q8 systems. Keep new editions out of teacher adaptation until the test split and use terms are settled.

- Validate [native lemma gains](validation/lemma/README.md) on independent Greek and Hebrew works. Investigate the 53 missed Wiki boundaries and 429 remaining POS misses including boundary failures with the joint decoder. Inspect lost readings before adjusting fallback priorities.
- Evaluate [CAMeL Tools](https://camel-tools.readthedocs.io/en/latest/api/disambig/bert.html) for Arabic clitic and feature ambiguity. Compare [UDPipe 1](https://ufal.mff.cuni.cz/udpipe/1) as a C++ reference. Audit annotation schemes before combining candidates.
- Train a contextual parser with a full relation inventory on the predicted word sequences. Compare with [existing reduced-label attachment](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/docs/validation/nlp/trees/README.md) on identical inputs before testing raw text.

- Test [direct Arabic POS supervision](validation/news-pos/README.md) on
  independently reviewed news. Audit the 122 missing intervals and
  101 incorrect tags after [article calibration](validation/news-crossfit/README.md).
  Separate partial alignments from tokenizer errors. Test context for the
  30 noun and proper name confusions in both directions. Check whether
  protecting contextual copula decisions avoids the nine additional PUD
  losses from VERB to AUX. Evaluate the 189 SCONJ predictions for ADP
  against an independent annotation guide. Keep PADT as a separate convention.
- Test the [Arabic name classifier](validation/name-net/README.md) on
  independently reviewed news with a stated PROPN convention. Measure
  changes to common nouns and adjectives separately. Keep the current
  classifier and [union](validation/union-names/README.md) fixed as controls.
  Review additional X proposals outside IAHLT mentions and collect POS
  labels for ambiguous nouns. The [larger fit](validation/projectable-names/README.md)
  increased noun errors on reviewed news. Keep reviewed test documents out of model selection.
- Verify [Arabic function words](validation/pud-tags/README.md) on independent
  news with explicit pronoun and determiner guidelines. Check the
  [context rules](validation/nominal-context/README.md) on reviewed sentences
  with verbal and auxiliary uses of كان and ليس. Prioritize noun and adjective
  agreement, including the 106 PUD nouns predicted for adjectives. Preserve
  the separate PADT baseline.
- Improve recall on independent Hebrew and Persian entity panels. Inspect
  Arabic token boundaries and the 3,584 training documents excluded after
  overlap screening. Keep [current development results](validation/README.md)
  as the baseline.
- Identify independently annotated Latin and Ancient Greek entity sources.
  Keep incidental names in historical texts separate from reviewed labels.
- Move beyond the [development results](validation/corpora/README.md).
  Validate Latin on independent non-documentary genres. Reconcile Persian
  feature schemes and measure both directions again on unseen publications.
  Test Arabic clitic analyses on further licensed news sources. Keep
  isolated forms separate from prose, and check QuranMorph terms before
  any distribution. Validate Hebrew multiword projections before scoring
  components. Preserve the blind [CrispFolio review panels](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/nlp-review-panels.md).
- Validate [contextual morphology](validation/context/README.md) on independent
  material. Prioritize Latin proper names, the Greek verb and tense regression,
  Hebrew segmentation and verb morphology, and Persian noun and adjective
  tagging. Compare on fixed feature-bearing targets with the published POS
  and lemma ceilings. Measure Arabic lemma errors separately from verb features.
- Validate the [joint decoder](validation/joint/README.md) on reserved
  works. Audit Greek fallback lemmas and Hebrew boundaries against an
  offline peer. Evaluate new readings on uncovered forms and test
  more context for ambiguous Latin and Persian words against the
  [selector results and candidate ceilings](validation/selector/README.md).
  Prioritize Persian POS errors and evaluate transfer with harmonized labels.
- Confirm [lemma-conditioned morphology](validation/paradigm/README.md)
  on reserved material. Investigate the 886 Greek feature errors with
  correct POS and lemma, particularly verbs. Investigate the remaining Hebrew POS errors on expanded words.
- Validate [Arabic news](validation/padt/README.md) on new documents with
  reviewed clitic boundaries. Investigate the 859 unseen spellings with
  incorrect complete readings and compare vocalized headwords against
  a second analyzer. Separate case and lemma errors.
- Check [Persian feature gains](validation/inflections/README.md)
  outside the source treebanks. Improve the POS and lemma ceilings.
  Recover the lost Latin and isolated Arabic feature bundles before
  recommending broader use.
- Verify [Arabic and Hebrew clitic readings](validation/clitics/README.md)
  and [the optional word model](validation/words/README.md) on
  independent documents with confidence bounds. Investigate the 80
  lost Arabic X readings and Hebrew verb features. Address the 31
  Hebrew ranges missed at printed boundaries and compare attachment
  labels on aligned words after expansion.

- Review [shared errors with Stanza](validation/peer/README.md)
  on new passages. Separate false agreements caused by segmentation
  from case and lemma errors. Inspect the 261 lost Arabic readings
  and test Hebrew verb candidates on both domains before adopting
  new fallback rules.

## AR-LEX: Offline lexical services (Arabic first, multilingual)

Audit 2026-12-28 — main `f13f3af` (CrispNLP), CrispFolio `3d1d9ae`, and CrispEmbed's current Arabic morphology C ABI v3. This supersedes the initial proposal to build a new Rust linguistic runtime. Keep CrispNLP's C++17 document API, CrispEmbed's existing morphology engine, and CrispFolio's portable packs and reader. No new Python runtime in apps. Python stdlib is acceptable for reproducible offline pack conversion. Reuse the [word decoder](validation/words/README.md) for fixed clitic expansions. The two older divergent Tafsir docs branches are superseded in the main README; review separately.

### Actual coverage and gaps

- CrispNLP already has five-language tokenization, POS, lemma, contextual feature models, NER, clitic expansion, alternative candidates, and a native CrispFolio inflection pack loader (`src/folio.cpp`). It has no public lexical-entry/derivation/form/example query API, independent licenced lexicon loader, full generation API or interactive paradigm view. The optional Arabic UniMorph models are isolated-form predictors, not a generator.
- CrispEmbed's `src/arabic_morph.h` already exposes manifest-verified native Camel Morph analysis, batched compact output and an opt-in context disambiguator. There is **no** generation/reinflection endpoint in that header; do not assume analyzer parity implies generator parity. The proofing binary profile omits derivational/gloss fields. Preserve upstream sense IDs, vocalized forms, root/pattern/voice and all remaining ambiguity; avoid reusing guessed roots as attested entries.
- CrispFolio already offers dictionaries, local text analysis, `folio inspect ar`, root evidence in `arabic_morph.dart`, Lane, OMW Arabic WordNet, Arabic ChainBank, Arabic verb statistics tables, Wiktionary and inflection packs in `packages/folio_import/lib/src/catalogue/lexicons.dart`. The current Arabic heuristic is a fallback, not an attested conjugator. The existing verb tables describe root/class/transitivity, not complete paradigms. Extend existing UI rather than add a duplicate dictionary.
- Tier A = commercial, redistribution and adaptations permitted without NC/SA/GPL conditions; Tier B = explicitly opt-in NC/SA/GPL data or tools, not bundled, mixed, or used to train Tier A weights. ND, research-only and unknown provenance fail closed. Code, tables, models, training sources, quantizations and translations are separate assets. Never infer a data licence from a repo's code licence. Require source URL, immutable revision, SHA-256, attribution, licence evidence, source-specific notices and transformation record before any publishing. App-store restrictions must not prevent recipients exercising data licence rights.

### Source-specific audit

| Asset | Actual upstream terms / status | Decision |
|---|---|---|
| [Camel Morph MSA v1.0 DB](https://github.com/CAMeL-Lab/camel_morph) | Explicit CC BY 4.0, NYU Abu Dhabi; builder MIT | A: use [existing cstr bundle](https://huggingface.co/cstr/camel-morph-msa-v1.0), prefer noprob to avoid PATB-derived scores; preserve notice and verified hashes. Full database license stated but probability provenance merits separate review. |
| [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools/blob/master/LICENSE) | MIT code; [default CALIMA MSA r13 DB and MLE](https://camel-tools.readthedocs.io/en/stable/reference/packages.html) GPL v2 | A code/reference with explicit CC BY DB; default data B, never auto-fetch. |
| [Arabic ChainBank v1.3](https://github.com/CAMeL-Lab/ArabicChainBank/blob/d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5/README.md#license) | CC BY 4.0 data, MIT scripts; derived from CamelMorph; gloss expansion | A; reuse existing Folio importer, provenance per edge; distinguish generated glosses from reviewed definitions. |
| [Arabic Verb Statistics Tables](https://github.com/M-Bakni/arabic-morphology/blob/1ec1d8e2bb36e7c1c850d733d784587b61859071/LICENSE.md) | Explicit CC BY 4.0 data | A; already catalogued. Root/verb-class and transitivity, not full conjugation or masdar. |
| [Arabic WordNet 4.1.0](https://github.com/Salah-Sal/arabic-wordnet-v4/tree/v4.1.0) | CC BY 4.0 LICENSE; NOTICE attributes OEWN CC BY 4.0 and Princeton WordNet; Gemini-generated translations | A declared; retrieved Princeton 3.0 official terms and actual OEWN 2024 notice (also references 3.1); preserve both. Pinned importer with unreviewed Arabic definitions and typed synset evidence; do not present translated examples as attestations. Distinct from existing OMW Arabic WordNet (B). |
| [CAMeLBERT-CA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-ca), [MSA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-msa), Mix | Apache-2.0 base weights as declared; not a trained morphology disambiguator | candidate A base as declared (CA training text OpenITI NC-SA; audit lineage); existing Folio frozen-encoder ranker trained on OpenITI NC-SA labels is B. Compare compact native models before further training or quantization. |
| [cstr Camel disambiguator](https://huggingface.co/cstr/camel-morph-msa-disambig) | CC BY-SA 4.0, Wikipedia-derived | B only (do not promote because runtime is MIT). |
| [UniMorph ara](https://github.com/unimorph/ara/tree/e9b7521ab75e3a7da6f996a428031164993e6f19) | CC BY-SA 3.0 per README | B; existing optional isolated paradigm model. |
| [Lane/Perseus Alpheios](https://github.com/alpheios-project/lan) | CC BY-SA 3.0 US for digitization | B, already in Folio. Historical printed work PD does not automatically clear digital edition. |
| [Qabas](https://sina.birzeit.edu/qabas/about) | CC BY-ND 4.0 | Exclude. SinaTools MIT code alone does not clear lexicons/weights. |
| [Tatoeba](https://tatoeba.org/en/downloads), [terms](https://tatoeba.org/en/terms_of_use) | CC BY 2.0 FR default text; CC0 subset, translation/audio separate | A text; retain sentence ID, contributor attributions and licence per linked sentence. |
| PADT, Wiktionary/Kaikki, old OMW, QuranMorph, Qutrub, Arramooz, BAMA, word2word | PADT NC-SA, Wiktionary/OMW SA; other source/version terms must be checked before use | B or hold, never treat unknown or research-only as open. Do not copy GPL implementations into A. |
| Lisān al-ʿArab, Tāj al-ʿArūs, Maqāyīs, Kitāb al-ʿAyn, Ṣiḥāḥ, Qāmūs, Hava/Steingass/Freytag/Kazimirski | Historical works potentially PD, modern transcription/edition rights differ | Acquire only cleared high-quality etexts per edition, prefer existing Folio/HF material; no blanket PD inference. |
| [CrispNLP-GGUF](https://huggingface.co/cstr/CrispNLP-GGUF) | Pinned file hashes; [published model card](https://huggingface.co/cstr/CrispNLP-GGUF/blob/534282385c96b41eda3925255e86c92f7f6634fc/README.md) declares MIT weights and restricted treebanks evaluation-only, Arabic training includes Hallberg/Hindawi, IAHLT and public-domain sources plus Stanza teacher predictions. Other optional corpus-specific predictors may use restricted training data. | Audit each checkpoint and teacher chain separately; do not conflate evaluation and training. |

### Implementation order and definition of done

| Lane | Owner / dependency | Acceptance |
|---|---|---|
| AR-LEX-01 | CrispNLP audit (this section) | Coverage and source register, no duplicate runtime. |
| AR-LEX-02 | CrispNLP lexical contract | Native offline multilingual index by written form, stable entry/sense ID, lemma and root; retain homographs and provenance; exact vs folded spelling explicit; abstain on OOV. |
| AR-LEX-03 | CrispEmbed then CrispNLP | Native ALMOR generation/reinflection with prefix/stem/suffix compatibility; compare full output with CAMeL Tools MIT reference using A DB only; case, state, mood, person, voice, weak/hamzated/geminate/quadriliteral forms; no guessed attestations. |
| AR-LEX-04 | CrispNLP + Folio packs | Broken/sound plurals, verbal nouns and derived nouns from attested lexical edges; separate multiple alternatives and form I classes; expose gaps. |
| AR-LEX-05 | CrispFolio | Reuse existing dictionary/reader/inspect UI; root, POS, glosses, canonical forms, paradigm, derivational family, examples and sources; native/desktop/wasm/mobile parity. |
| AR-LEX-06 | CrispFolio | Per-edition historical dictionary clearance/import, HF pin + digest, attribution and tier. Prefer corrected e-texts; no facsimiles now. |
| AR-LEX-07 | CrispFolio | Concordance with source/edition/ref and original sentence; source tiers, citation, genre/century filters; Tatoeba modern supplement. Avoid generated sentences presented as attested. |
| AR-LEX-08 | CrispFolio / CrispNLP | Native WordNet 4.1 converter with sense IDs, synset/ILI and companion notices; independent gloss review, compact/mobile integration and Folio distribution remain open. Keep isolated from SA WordNet. |
| AR-LEX-09 | CrispNLP | Compare existing native candidate ranker and opt-in B HMM; train A-only contextual ranker from approved corpora, documented licences and independent held-out documents; calibrated confidence/abstention. |
| AR-LEX-10 | CrispEmbed + quantize | Only if beneficial, convert CAMeLBERT classical/MSA Q8/Q4_K with original-vs-native intermediate parity, critical tensor precision and accuracy/memory/latency; publish on cstr after licence audit. |
| AR-LEX-11 | CrispFolio | Historical domain, century, genre and sense provenance; compare CA/MSA/Quranic without treating MSA as classical gold. |
| AR-LEX-12 | CrispFolio | English/German/French/Latin glosses with language + sense + licence; distinguish translation from source. |
| AR-LEX-13 | CrispNLP/Folio | DMG transliteration and diacritics; preserve original and ambiguous readings, do not overwrite edition. |
| AR-LEX-14 | CrispFolio | Flashcards, root families and inflection practice only on attested/validated forms. |
| AR-LEX-15 | All | Independent Classical/MSA panels including ambiguous forms and weak verbs; exact roots/lemmas, candidate coverage, paradigm recall/precision, gloss quality, latency/RSS. No accuracy claims from fixtures. |
| AR-LEX-16 | CrispNLP | Same data contract for Hebrew, Greek, Latin, Persian, Syriac; explicit language-specific morphology and normalization. |

Start AR-LEX-02/04/15/16 with a portable versioned lexical data contract and native lookup; acquire/import A data in-place after licence/hash checks. Keep source assets external, preserve all notice metadata, keep C++ dependency footprint small. Validate locally; one targeted CI run when a complete code batch is ready, no data-only CI jobs.

Progress: AR-LEX-02/04/15/16 initial native lexical index, CLI and pinned ChainBank importer implemented; see [LEXICON.md](LEXICON.md) for the real-data smoke test and limitations. AR-LEX-03 native generation now merged in [CrispEmbed ABI 4](https://github.com/CrispStrobe/CrispEmbed/commit/fac4dc9461d4b44a95ab821d2715f4c689dde5ea): 67/67 queries, 2,749 analyses, exact text and binary-projected reference parity. Native combined dictionary bridge joins source-scoped lexical evidence and generation. Full reinflection, independent evaluation and mobile/wasm release remain open. [Folio integration plan](https://github.com/CrispStrobe/CrispFolio/commit/07eadba5c8bd9578ca45f8ac07ddbf42206d104a) tracks existing GUI, per-edition acquisition, WordNet notice clearance, Tatoeba, and disambiguation.

Tatoeba audit follow-up: Folio already contains an EN-DE importer, but it does not retain both sentence IDs, individual authors and per-sentence licence. Fix that contract before adding Arabic pairs; acquire a pinned attributed export, not dynamic uncredited snippets.

**AR-LEX-17 — compact portable index (claimed 2026-12-28).** Build a deterministic, versioned random-access binary pack from validated CRISP-LEXICON v1; preserve every entry, source, relation and exact/folded match. C++ reader with bounded allocations and on-demand file-backed access, no extra runtime dependencies, and a common JSON interface for the Arabic dictionary. Compare byte-for-byte JSON on ChainBank and WordNet, check malformed/truncated files and licence gates, measure cold time/RSS/size. Add an interoperable Dart reader only after format validation; publication of separately downloadable packs requires verified digest and notices. No duplicate indexing or mandatory network. Reuse an existing native CI job rather than spawning multiple jobs.

AR-LEX-17 native format/reader/writer complete and locally verified: ChainBank 366/366 and WordNet 300/300 exact JSON comparison queries; CLI supports mixed text/binary packs and combined dictionary tests pass. See [format and benchmark receipt](LEXICON.md#crlex2-file-backed-binary-packs). ChainBank 11.4 MB, WordNet 85.8 MB, standalone query peak RSS ~7.9 MiB. Dart consumer, independently verified publication and device testing remain open. No broad CI run launched for this locally validated batch.

**AR-LEX-18 — explicitly evidenced maṣdar candidates (claimed 2026-12-28).** In the combined Arabic dictionary, surface only direct ChainBank verb→noun derivation edges with reviewed class identifiers; never infer a maṣdar from a shared root or label every deverbal noun a canonical verbal noun. Match the vocalized head and root of each analyzer candidate; retain original relation class, source-local IDs, row reference, licence, and unreviewed status. Distinguish ordinary verbal-noun, mīm/other masdar candidate categories; exclude places, instruments, personal/participial derivatives and artificial abstract nouns. Evaluate strong, weak, derived, homographic and unknown inputs; compare text/compact responses. Keep no-attestation cases explicit.

AR-LEX-18 implemented: explicit `masdarCandidates` preserving source-local edges, root, exact vocalized parent, licence and unreviewed-derivation classification. Independent direct CSV row comparison over 24 selected queries (56 verb candidates, 40 nonempty, 105 qualifying source edges) passed with exact text/compact combined JSON parity. This tests source integrity, not canonical maṣdar accuracy; 16 candidates had no qualifying direct edges and must abstain. Classical validation remains open. See LEXICON.md.

AR-LEX-17 cross-repository receipt: Dart core/CLI consumer and source-pinned registry merged in [CrispFolio](https://github.com/CrispStrobe/CrispFolio/commit/1ac23dbb277d4b9cc7b40e2938dc29a5044f512e). [Immutable HF dataset release](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/0b2ad5b01ab5dd178c84e247390c7f6e3467f865/lexical/v2) holds both CC BY 4.0 compact packs with all accompanying attribution/notices; [one publication workflow](https://github.com/CrispStrobe/CrispFolio/actions/runs/52401911961) rebuilt and verified 13 downloaded files by SHA-256. Dart query and pagination matches native; complete core test suite 476 passes; verified CLI and shared MCP registry. For the Flutter reader and remaining device checks see AR-LEX-20.

### AR-LEX-20 · Portable Arabic principal forms (2026-12-29)

Implemented the [offline generator and inverse checks](https://github.com/CrispStrobe/CrispNLP/commit/706e7fe0342e3de8f2f759cd5d86c8438796a43b). The [CrispFolio publisher](https://github.com/CrispStrobe/CrispFolio/actions/runs/52406547740) rebuilt the table from pinned public inputs, checked 57,851 generated field variants, and verified the [released table and notices](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3). This lets the reader use the native results without embedding the generator. See [coverage and scope](LEXICON.md#portable-arabic-principal-forms).

The [CrispFolio reader](https://github.com/CrispStrobe/CrispFolio/commit/1e738ed2b9a29e115b390f05ca061e846e141e32) now reads the portable table offline. The [reader follow-up](https://github.com/CrispStrobe/CrispFolio/commit/2bfd932d93cf51a33e3ce547c825ba9560caa51e) shows the first occurrence near the selected reading. A spelling match gives no evidence that the author used that sense. After a miss on both the spelling and supplied lemmas, the app may suggest a nominal reading without the definite article. This is a reader heuristic. It leaves native CRLEX2 results, generated entries and exact or root queries unchanged. Both released dictionaries passed offline installation, lookup and removal in headless Flutter. Test on physical Android and iOS devices before claiming device performance.

Independent review of homographs, lexicalized nouns and the application of modern forms to historical passages remains open. Keep proofing probabilities and external disambiguation models out of this export.
