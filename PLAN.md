# Open work

## Acceptance criteria

Track each language, period and task separately. For a claim above 95%, require a fresh reviewed panel and a lower 95% confidence bound above the target, resampling whole documents. Preserve all abstentions and boundary misses in the denominator. Report coverage and the number of independent documents. Keep these development panels separate from final evaluation.

- Score token boundaries and complete typed entity spans with F1. Score explicit lemmas, UPOS, exact bundles and joint readings separately. For parsing report attachment with both the head and label correct. Publish both surface and fully segmented word results before claiming UD comparability.
- Keep whole works, parallel passages and editions together. Reserve authors and genres before training. Split Koine from classical Greek, biblical from modern Hebrew, and classical from modern Arabic. Include historical Latin and Persian outside familiar treebanks.

## Native models

- Validate [native lemma gains](validation/lemma/README.md) on independent Greek and Hebrew works. Investigate the 53 missed Hebrew Wiki boundaries and 726 POS misses, including boundary failures. Inspect lost readings before adjusting fallback priorities. Extend evaluation to unseen Latin, Arabic and Persian inflections.
- Evaluate [CAMeL Tools](https://camel-tools.readthedocs.io/en/latest/api/disambig/bert.html) for Arabic clitic and feature ambiguity. Compare [UDPipe 1](https://ufal.mff.cuni.cz/udpipe/1) as a C++ reference. Audit annotation schemes before combining candidates.
- Train a contextual parser with a full relation inventory and an explicit clitic segmentation stage. Compare with [existing reduced-label attachment](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/docs/validation/nlp/trees/README.md) on identical inputs before testing raw text.

- Improve recall on independent Hebrew and Persian entity panels. Inspect
  Arabic token boundaries and the 3,584 training documents excluded after
  overlap screening. Keep [current development results](validation/README.md)
  as the baseline.
- Identify independently annotated Latin and Ancient Greek entity sources.
  Keep incidental names in historical texts separate from reviewed labels.
- Expand supervised morphology for Latin, Arabic and Persian. Validate
  clitic projections before scoring Hebrew multiword components. Preserve
  the blind [CrispFolio review panels](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/nlp-review-panels.md).
- Evaluate supervised Latin, Arabic and Persian morphology in isolated
  optional layers. Screen development overlap, document source terms and
  preserve all existing model files and defaults.
