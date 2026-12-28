# Open work

## Acceptance criteria

Track each language, period and task separately. For a claim above 95%, require a fresh reviewed panel and a lower 95% confidence bound above the target, resampling whole documents. Preserve all abstentions and boundary misses in the denominator. Report coverage and the number of independent documents. Keep these development panels separate from final evaluation.

- Score token boundaries and complete typed entity spans with F1. Score explicit lemmas, UPOS, exact bundles and joint readings separately. For parsing report attachment with both the head and label correct. Publish both surface and fully segmented word results before claiming UD comparability.
- Keep whole works, parallel passages and editions together. Reserve authors and genres before training. Split Koine from classical Greek, biblical from modern Hebrew, and classical from modern Arabic. Include historical Latin and Persian outside familiar treebanks.

## Native models

- Validate [native lemma gains](validation/lemma/README.md) on independent Greek and Hebrew works. Investigate the 53 missed Wiki boundaries and 429 remaining POS misses including boundary failures with the joint decoder. Inspect lost readings before adjusting fallback priorities.
- Evaluate [CAMeL Tools](https://camel-tools.readthedocs.io/en/latest/api/disambig/bert.html) for Arabic clitic and feature ambiguity. Compare [UDPipe 1](https://ufal.mff.cuni.cz/udpipe/1) as a C++ reference. Audit annotation schemes before combining candidates.
- Train a contextual parser with a full relation inventory on the predicted word sequences. Compare with [existing reduced-label attachment](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/docs/validation/nlp/trees/README.md) on identical inputs before testing raw text.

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
  on independent documents with confidence bounds. Recover the Arabic
  single-word regressions, measure case errors on attached words, and
  address the 31 Hebrew ranges missed at the printed token boundaries.
  Compare attachment labels after expansion on aligned words.
- In progress on `codex/nlp-word-readings` from `f13f3af`. Hold the
  Arabic and Hebrew clitic expansions fixed. Fit word-level fallback
  and agreement models and measure complete readings and case errors
  separately on attached and standalone words.
