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
