# Native model compatibility

The default build fetches [CrispEmbed at this revision](https://github.com/CrispStrobe/CrispEmbed/tree/5bee95b197fecd00488804545d30c8d353e16768). Its v3 decoder optimizes dependency scores across each sentence, with one self-headed root. The Hebrew entity threshold favors recall. [Five-language results and the precision tradeoff](https://github.com/CrispStrobe/CrispEmbed/blob/2c0b60e0c54a0dc3087e52114d6c4d36334860b6/docs/validation/nlp/trees/README.md) refer to the unmodified model outputs, before any optional phrase rules.

The [Arabic v3 component tags](https://github.com/CrispStrobe/CrispEmbed/blob/5bee95b197fecd00488804545d30c8d353e16768/docs/validation/nlp/arabic-joint-review/README.md) are available through both the native document and [the component view](README.md#read-literal-clitic-tags). The model files in `data/models.tsv` stay unchanged. Use a fresh checkout of the runtime when moving up from the previous pin.

The optional Biblical Hebrew clitic checkpoint adds parallel component tags for source-aligned splits in native JSON. The CLI retained source cantillation and matched the standalone helper on pointed and cantillated samples.

On hosted Linux x64 the document contract passed. Each of the five model digests matched `data/models.tsv`. The doubled examples in `scripts/parity.sh` gave byte-identical JSON from the native export and the standalone CrispEmbed helper. Rerun the comparison after the README build steps.

```sh
bash scripts/parity.sh
python3 tests/components.py
```

To replay the earlier dependency and entity decisions, export `CRISPEMBED_NLP_LEGACY_DECODE=1` before running both binaries. Build in a fresh directory when changing the runtime revision.

For Latin, the former word lookup skipped ASCII uppercase letters because the Unicode substitution table starts at U+00C0. Both morphology and phrase lookup now use the runtime's lowercase helper. Regenerate any morphology tables built with the earlier case-sensitive keys. The tests cover the capitalized form *Puellas*, an all-caps multiword name and lowercase *roma*.

## Literal component check, 1 January 2027

A hosted Linux CPU build against [the pinned runtime](https://github.com/CrispStrobe/CrispEmbed/tree/5bee95b197fecd00488804545d30c8d353e16768) passed the 14 tests in the README and verified all five model digests. Native JSON matched the standalone helper byte for byte on the doubled examples. The [component test](tests/components.py) checked repeated input lines, source bytes, parent indices and native tags.

| Fixture | Written tokens | Components |
|---|---:|---:|
| Arabic with a supplementary character | 9 | 12 |
| Ancient Greek | 7 | 7 |
| Hebrew, general model | 6 | 6 |
| Persian | 8 | 8 |
| Latin | 6 | 6 |

The Arabic offsets and tags also matched the independent span export from `eval-crisp-ar --component-spans`. This checks the API contract on a shared fixture. For POS accuracy and boundary F1 see the [treebank comparison](https://github.com/CrispStrobe/CrispEmbed/blob/5bee95b197fecd00488804545d30c8d353e16768/docs/validation/nlp/arabic-joint-review/README.md).

## Optional Arabic article boundaries, 1 January 2027

The [article evaluation](validation/articles/README.md) compares two outputs of the same Arabic general Q8 on the same input windows. Both native baselines match their archived counts exactly. The additional `DET` spans are computed in CrispNLP after native inference. The default CLI retains the original segmentation. The hosted build passed all 14 contract tests, all five native JSON comparisons and the component checks, including invalid option combinations and byte offsets on pointed Arabic.

## Optional Arabic name resolution, 1 January 2027

The [name comparison](validation/names/README.md) uses the person and place labels already emitted by the general Q8. The option helps PUD and WikiNews and reduces exact agreement with PADT. The native view remains the default. The hosted CPU run passed all 14 contract tests, preserved byte-identical native JSON on all five language samples and reproduced the four archived POS baselines. All 9,829 IAHLT validation and test records entered the separate mention check.

## Long component input, 1 January 2027

The native 512-token sentence limit rejected one record in the [Arabic IAHLT test split](validation/names/README.md#evaluation-design). The first comparison processed it manually in two windows. The C++ component view now performs this recovery automatically while retaining document-relative offsets. Full dependency output retains the original sentence limit.

A hosted CPU build passed all 14 contract tests and the five native JSON comparisons. The [CLI tests](tests/components.py) rebuilt the complete token sequence after one cut in Latin, Greek, Hebrew and Persian and two in Arabic. The next line matched standalone analysis. An overlong Arabic word still triggered the original error.

The [IAHLT regression check](scripts/check_long_components.py) confirmed the native failure on the 570-token record. The recovered output matched the independently processed windows in every field, including parent indices and byte ranges. Both the native tag view and the name view returned 607 components. Enabling both name resolution and article splitting returned 635. These checks measure recovery and alignment. The context available to each prediction ends at a window boundary.

After the README build and model download, run the following from the repository root with Python 3.10+.

```sh
python3 tests/components.py
curl -fsSL --retry 4 https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a/iahlt_ner_test.jsonl -o inputs/iahlt_ner_test.jsonl
python3 scripts/check_long_components.py inputs/iahlt_ner_test.jsonl
```

## Optional nominal adverbs, 1 January 2027

The [four reference comparisons](validation/nominals/README.md) keep every byte range fixed. The nominal view matches the WikiNews convention for most of the previously observed ADP to NOUN disagreements. It loses agreement on both Arabic UD treebanks. Native output remains the default. The hosted CPU run passed all 14 contract tests, all five native JSON comparisons and the long component checks with the three Arabic options combined.

## Arabic name calibration, 1 January 2027

The [screened validation comparison](validation/name-context/README.md) tested extending name resolution to NOUN and ADJ. None of the contextual groups qualified. Repeated spelling evidence produced 13 supported examples in 12,500 validation words, too few for the planned decision. The existing X-only option and the default output stay unchanged.

## Arabic names in JSON and CoNLL-U, 1 January 2027

With the general Arabic Q8, `--resolve-names` can now supply a written PROPN reading before morphology and noun chunking. The default stays off. The [paired evaluation](validation/surface-names/README.md) measured exact written span and POS F1. PUD rose from 62.23% to 65.89% and IAHLT rose from 64.77% to 66.98%. All 66 IAHLT corrections came from one article. PADT fell from 94.75% to 92.25% because its reference often keeps X.

The hosted CPU build passed 14 contract tests and matched native JSON in all five languages. Across 1,821 sentences, the checker verified native JSON equality, the corresponding component changes and CoNLL-U output against JSON readings. The [blank Arabic press packet](validation/press/README.md) remains separate from this evaluation.

## CrispFolio fallback with Arabic names, 1 January 2027

The [integrated C++ source](https://github.com/CrispStrobe/CrispNLP/tree/0c506d664112dc050e4b170ac82aaecea4e6a020) keeps the primary dictionary lookup first. A missing entry can use the fallback independently of the Arabic name reading. The [integration test](tests/fallback.py) constructs temporary FOLIO1 packs, checks rejection of a fallback alone, and verifies primary priority, the candidate lists and native JSON with the reading on and off.

After building and downloading the models, run `python3 tests/fallback.py`. The hosted CPU run passed with six resolved names, all 14 contract tests, the component CLI tests and native JSON parity in all five languages. Repeating the [written POS evaluation](validation/surface-names/README.md) with the combined runtime produced the same counts, per-article changes, labels and scores. The only difference in the JSON file was the runtime source hash.

Use the same evaluation inputs and Python environment to verify the combined build at the revision above.

```sh
python3 scripts/check_surface_names.py combined.json
printf '%s  combined.json\n' 09641b516978119bac0e9264301ee0b76f9d8cdf457623ef9071bc41228bb2c4 | sha256sum -c -
```

## Learned literal boundaries, 2 January 2027

The opt-in `--learned-splits` view uses the existing Arabic or Hebrew expansion model. A different partition is accepted only when it maps back to the original bytes. Native tags are preserved on unchanged partitions. The [paired results and reproduction steps](validation/learned-splits/README.md) include all five panels and the hashes of both auxiliary models.

On hosted CPU, both builds passed all 14 contract tests, the component and fallback CLI checks and the five native JSON comparisons. The second build also ran the new Arabic and Hebrew CLI cases for this mode, including restored letters and disabled clitic processing. The Arabic fit retained 5,879 training sentences. The modern Hebrew fit reproduced the archived model checksum. Neither general GGUF changed.

## Optional component POS calibration, 2 January 2027

The [C++ selector](validation/component-pos/README.md) chooses between existing POS tags on identical component partitions. It reads a separate model alongside the clitic model. Omit `--component-pos` for the previous behavior. Written POS, expanded forms and native GGUF files are unchanged.

The hosted CPU build passed all 14 contract tests, component CLI checks and the CrispFolio fallback test. Native JSON matched in Latin, Ancient Greek, Hebrew, Arabic and Persian. Tests cover insufficient support, a more specific veto, wrong-language and truncated models, restored spellings, and the precedence of name and nominal readings.

The first exploratory run used complete development sets. The reported run separately screened calibration against test text and deduplicated it before fitting. Across 2,171 test sentences the scorer verified every component field except the proposed tag, reproduced all prior baseline counts and confirmed each changed tag in the corresponding expanded model output. Net correct tags increased by 40 on PADT, 16 on PUD and 201 on HTB. The PUD paired interval includes zero.

## Optional Arabic neural name classifier, 2 January 2027

The [C++ model](validation/name-net/README.md) adds contextual name predictions to `--resolve-names` when `--name-model FILE` is set. Train it with `train-name-net` and the same general Arabic GGUF. The file is separate from the GGUF and requires no clitic model. Recompile C++ clients after the additions to `Config` and `Document`.

The first experiment promoted adjectives inside entity mentions, losing 76 correct PUD tags for four fixes. The guarded decoder preserves adjectives. With identical weights it gained 92 net correct PUD tags on native component boundaries and 98 with learned splits and POS selection. The five reviewed IAHLT articles gained two. PADT lost 280, so leave name resolution off for that convention. The PUD comparison informed the guard and needs independent replication.

The hosted CPU builds passed 14 contract tests, the components and CrispFolio CLI checks and byte comparisons of all five languages' native JSON examples. Training and export reproduced the same 2,511,533-byte file. The CLI comparison covered 2,030 written tokens in 103 inputs.

## Optional Arabic PUD tag conventions, 2 January 2027

The [C++ projection](validation/pud-tags/README.md) supports `--pud-tags` for Arabic components, JSON and CoNLL-U. It uses no additional model. Recompile C++ clients after the addition of `Config::pud_tags`. The default output and GGUF files stay unchanged.

The two complete hosted CPU builds passed all 14 contract tests, component and fallback checks and the five native JSON example comparisons. Tests include sentence boundaries, marked spellings, pronoun suffixes, ambiguous forms, invalid language and format combinations, and agreement between written JSON and CoNLL-U. A third CLI build isolated the interaction with built-in names.

With built-in names the projection gained 550 net correct PUD components, raising span and POS F1 from 77.76% to 80.45%. With neural names, learned splits and the POS selector, the gain was 601, from 79.94% to 82.87%. PUD inventories informed the rules. On PADT with learned splits and the selector it lost 728 net correct components. Keep the option off for that convention.

## Arabic organization evidence and paired name models, 2 January 2027

[Two optional extensions](validation/name-pair/README.md) supply more proper names on unknown words. The built-in ORG option uses the existing general GGUF. The paired file preserves the prior classifier for nouns and uses broader supervision for X. Recompile C++ clients after the addition to `Config`. Existing single-network files and the plain `--resolve-names` flag remain supported.

The hosted CPU build passed all 14 contract tests, the components and fallback CLI checks and the five native JSON example comparisons. The checks verified both training digests, rejected malformed pairs, and preserved prior native and component boundaries. The [passage audit](validation/passage-pos/README.md) reproduced the four earlier settings on all ten text IDs in a separate build. Preserving the original POS convention mattered more on these passages than adding the PUD tag projection.

## Arabic nominal context, 2 January 2027

The [context rules](validation/nominal-context/README.md) run in C++ on Arabic JSON, CoNLL-U and component output. Use `--nominal-context` independently or `--pud-tags=context` to also apply the PUD conventions with a check for verbal uses of copulas. Recompile C++ clients after the addition of `Config::nominal_context`. Defaults and model files are unchanged.

The final hosted CPU run reproduced all nine prior comparisons after separating the options. All 14 contract tests passed, as did the component and fallback checks and the five native JSON example comparisons. Adding context to the earlier PUD settings raised PUD component span and POS F1 from 80.82% to 82.08% with built-in organization names and from 83.68% to 84.96% with the three learned models. These are development results. With PUD tags off, adding context to built-in names gained 19 net correct classical components on Al-Ansari and lost four modern ones. Keep both options off on PADT.

## Projectable Arabic name proposals, 2 January 2027

The C++ name trainer accepts `--projectable` to exclude unusable validation decisions from its threshold search. The original CLI and C++ signatures remain available. No deployed model or default changes. [Training and transfer measurements](validation/projectable-names/README.md) show that the small models kept their active thresholds. The larger pair gained four net correct PUD components with learned splits, POS selection and contextual tags but lost seven correct tags on reviewed IAHLT words. The [single-GGUF name rules](validation/name-links/README.md) did not qualify on validation.

The hosted CPU build passed all 14 contract tests, the components and fallback checks and the five native JSON example comparisons. Replacing only the threshold lines restored both original model checksums. The selected pair also passed JSON, CoNLL-U and component agreement checks on 2,030 tokens.

## Optional union of Arabic X classifiers, 2 January 2027

The [C++ model loader](validation/union-names/README.md) accepts a three-network file through the existing name model option. Only native unknown words receive the additional vote. Existing single models, pairs and the default GGUF path retain their behavior. The hosted build passed all 14 contract tests, component and fallback checks and the five native JSON example comparisons. The union matched the expected decisions on all 8,098 screened words. The loader rejected malformed files.

With contextual PUD tags and the learned splitter and selector, the union corrected 23 additional tags on Arabic PUD and lost none, bringing joint F1 to 85.08%. The union lost 29 on PADT. Only three of six extra scored IAHLT proposals were inside mentions. Keep the union experimental.

## Arabic news component classifier and single-file packaging, 2 January 2027

[Direct supervision](validation/news-pos/README.md) adds an optional component classifier and a C++ packer. Recompile C++ clients after the additions to Config and Document. Existing model paths and defaults are unchanged. A research GGUF can carry the extra classifier and supply it when explicitly requested. Only the training recipe and aggregate reports are public.

The two hosted CPU builds passed all 14 contract tests, component and fallback checks and the five native JSON example comparisons. The [single-file check](validation/news-pos/pack.json) preserved 45 tensor descriptors and the complete tensor payload. It reproduced separate-file results for native output and three component settings on 1,146 sentences.

With direct supervision the general model gained 159 correct tags on 2,213 matched IAHLT test components. One-file PUD joint F1 reached 83.13% with built-in names and context. With three further auxiliary models it reached 85.80%. On PADT the classifier reduced general component F1 by 5.86 points. Keep it off for that convention.

## Arabic news component boundaries, 2 January 2027

[Boundary repair](validation/news-splits/README.md) extends the optional Arabic classifier. Version 1 remains usable for POS. Version 2 supports `--news-splits` or `ComponentMode::ArabicNewsSplits`. The classifier fits and runs in C++. The general model, written tokens and default CLI settings are unchanged.

The [hosted CPU evaluation](validation/news-splits/splits.json) reproduced both previous news output digests on IAHLT test and PUD, with and without built-in names and contextual tags. The new one-file configuration gained 69 correct IAHLT span and POS pairs and 647 on PUD with names and context. Single-file PUD joint F1 rose from 83.13% to 85.44%. The PADT result remains below the general model. The build passed all 14 contract tests, component and fallback checks and native JSON comparisons for all five languages.

## Arabic news POS calibration by article, 2 January 2027

[Cross-fitting](validation/news-crossfit/README.md) is a training option. The C++ runtime loads the existing model format and takes the same flags as the boundary model. The [evaluation](validation/news-crossfit/crossfit.json) checked that every non-threshold record was identical, reproduced the earlier model hash and matched sidecar and embedded output on 1,146 sentences. The new GGUF adds 128 bytes. Hosted CPU tests passed all 14 contracts, the component and fallback checks and native JSON comparisons for five languages.

The new thresholds netted 19 correct IAHLT tags and 83 PUD tags with built-in names and contextual tags. PADT lost 317 correct tags and modern passages lost 12. The general release and defaults are unchanged.
