# Open work

- Improve recall on independent Hebrew and Persian entity panels. Inspect
  Arabic token boundaries and the 3,584 training documents excluded after
  overlap screening. Keep [current development results](validation/README.md)
  as the baseline.
- Identify independently annotated Latin and Ancient Greek entity sources.
  Keep incidental names in historical texts separate from reviewed labels.
- Expand supervised morphology for Latin, Arabic and Persian. Validate
  clitic projections before scoring Hebrew multiword components. Preserve
  the blind [CrispFolio review panels](https://github.com/CrispStrobe/CrispFolio/blob/358a7ecc558b0d0c8cf8b06cf2f0c7c05733e5c4/docs/nlp-review-panels.md).
- Evaluate a separate lemma predictor and contextual feature classifier
  on the fixed Greek and Hebrew development inputs. Compare external
  CoNLL-U predictions on matching surfaces and retain the original models.
