# Native model compatibility

The default build fetches [CrispEmbed at this revision](https://github.com/CrispStrobe/CrispEmbed/tree/639e6d40d1c65d539fc3c35358f1fb2e495126bc). Its v3 decoder optimizes dependency scores across each sentence, with one self-headed root. The Hebrew entity threshold favors recall. [Five-language results and the precision tradeoff](https://github.com/CrispStrobe/CrispEmbed/blob/639e6d40d1c65d539fc3c35358f1fb2e495126bc/docs/validation/nlp/trees/README.md) refer to the unmodified model outputs, before any optional phrase rules.

On hosted Linux x64 the document contract passed. Each of the five model digests matched `data/models.tsv`. The doubled examples in `scripts/parity.sh` gave byte-identical JSON from the native export and the standalone CrispEmbed helper. Rerun the comparison after the README build steps.

```sh
bash scripts/parity.sh
```

To replay the earlier dependency and entity decisions, export `CRISPEMBED_NLP_LEGACY_DECODE=1` before running both binaries. Build in a fresh directory when changing the runtime revision.

For Latin, the former word lookup skipped ASCII uppercase letters because the Unicode substitution table starts at U+00C0. Both morphology and phrase lookup now use the runtime's lowercase helper. Regenerate any morphology tables built with the earlier case-sensitive keys. The tests cover the capitalized form *Puellas*, an all-caps multiword name and lowercase *roma*.
