# Arabic names in the component view

The [article audit](../articles/README.md#which-words-changed) found many matching noun spans tagged X or ADP. The general Arabic Q8 already predicts a separate person, place or organization label. Its [native decoder](https://github.com/CrispStrobe/CrispEmbed/blob/5bee95b197fecd00488804545d30c8d353e16768/src/nlp/context.cpp) uses a separate threshold when the written tag is X.

The C++ option `--resolve-names` uses that evidence without another inference pass. A component qualifies if its written token has an exact native PER or LOC match, the written tag is X and only one emitted component has tag X. It must contain at least two Arabic letters after excluding vowel marks and elongation, with no digits, punctuation or foreign letters. The component becomes PROPN. Its text, byte interval and parent remain identical. Organization names, optional phrase rules and external entity models supply no votes. An ADP is never relabeled.

## Results on 1 January 2027

| Panel | Reference components | Exact span and tag F1 before | With name resolution | Net correct components |
| --- | ---: | ---: | ---: | ---: |
| WikiNews | 24,393 | 78.45% | 81.03% | +614 |
| NoorGhateh | 435 | 83.69% | 83.92% | +1 |
| Arabic PUD | 20,747 | 74.27% | 77.76% | +715 |
| Arabic PADT | 26,775 | 92.80% | 90.66% | −571 |

**Keep the native view for PADT.** The [earlier name study](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/docs/validation/nlp/arabic-name-candidates/README.md) counted 1,728 PROPN labels on PUD supplied surfaces and 28 on PADT. This change improves the PUD interpretation at a substantial cost on PADT. It leaves all boundaries and native POS predictions intact. No new weights were fitted.

On WikiNews, the entity head identified 614 of the 995 reference noun spans tagged X and none of the 498 tagged ADP. The new view fixed the full analysis of 614 words and lost none on this projection. The resulting 12,750 completely correct words out of 16,480 still leave 1,384 with boundary errors and 2,346 with correct boundaries but a wrong tag. The ADP disagreements need a separate comparison of annotation conventions.

### How often the proposed names fall inside annotated mentions

| IAHLT split | Records | Proposals | Inside a person or place mention | Share |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4,914 | 9,684 | 8,663 | 89.46% |
| Test | 4,915 | 9,933 | 8,863 | 89.23% |

All 4,915 test records were scored. One needed two windows. On the test split, 1,070 proposed names fell outside a matching mention. This measure cannot establish proper-noun POS accuracy. The [aggregate counts](names.json) include both IAHLT splits, all four POS comparisons and the model, scorer and reference identifiers.

## Evaluation design

The [IAHLT validation and test files](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) come from the Israeli Association of Human Language Technologies under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [existing entity head](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/docs/validation/nlp/arabic-registers/README.md) used the train split and its decoder thresholds used validation. This check freezes both. It replaces each carriage return or newline with one space for line input and converts character offsets to UTF-8 bytes. A proposal counts as supported if its entire component falls within a gold PER, LOC or GPE mention. This is a proxy for name membership. A multiword place name can include common nouns.

The [WikiNews and NoorGhateh comparisons](../articles/README.md) use `--split-articles` in both arms. QCRI accepts PROPN or NOUN for a noun. NoorGhateh groups both under nominal. The [PADT and PUD comparisons](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/docs/validation/nlp/arabic-single-pass/README.md) keep articles attached and require exact UPOS. Both use literal raw components and mask spelling changes. All comparisons use complete eligible panels, including windows flagged for replay overlap in earlier studies. WikiNews motivated the diagnostic. No reference labels entered a fit.

* [UD Arabic PADT](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/30c8a6fc7f16adee5b2986632d3786b56aef2e6c) by the Prague Arabic Dependency Treebank authors and UD Arabic PADT contributors, CC BY-NC-SA 3.0, test split only.
* [UD Arabic PUD](https://github.com/UniversalDependencies/UD_Arabic-PUD/tree/c606299bc9eb8baa6c61c8dd3efc9a0fbf73aa87) by [Uszkoreit et al.](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/tools/nlp/transfer_sources.json), CC BY-SA 3.0, test split only.

The first two runs completed validation but hit the native 512-token sentence limit on IAHLT test. A Python estimate of sentence length missed the overflow. The final check uses the C++ tokenizer without a model on records longer than 512 characters. For any sentence above 512 tokens, it cuts at native token boundaries every 480 tokens. It adds the original UTF-8 byte offset back to each prediction before checking the same annotations. This can reduce context near a cut. The native document limit stays unchanged. The component CLI now handles this case directly.

## Reproduce

Use the [build instructions](../../README.md#get-started) in a fresh checkout, including the model download. The [evaluation script](../../scripts/check_names.py) needs Python 3.10+, gguf 0.17.1, PyTorch, NumPy, SciPy and requests. The production binary only needs the original Arabic GGUF. The script compares CLI outputs byte for byte except for verified X to PROPN substitutions, and requires exact archived baselines on all four POS panels.

```sh
set -eu
bash scripts/parity.sh
python3 tests/components.py
git init -q evaluation
git -C evaluation remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C evaluation sparse-checkout init --cone
git -C evaluation sparse-checkout set tools/nlp tools/arabic_nlp docs/validation/nlp/arabic-single-pass
git -C evaluation fetch --filter=blob:none --depth=1 origin 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
git -C evaluation checkout --detach 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
export PYTHONPATH="$PWD/evaluation/tools/nlp:$PWD/evaluation/tools/arabic_nlp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
curl -fsSL --retry 3 https://raw.githubusercontent.com/kdarwish/Farasa/d1fa27050cee4af81b47b6f39ac671cefb22e049/WikiNews.pos.ref -o WikiNews.pos.ref
curl -fsSL --retry 2 https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content -o noor.xml || curl -fsSL --retry 2 'https://zenodo.org/records/18138582/files/NoorGhateh_wordsxml.xml?download=1' -o noor.xml

for part in val test; do
  curl -fsSL --retry 4 "https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a/iahlt_ner_$part.jsonl" -o "iahlt_ner_$part.jsonl"
done
for corpus in ar_pud padt; do
  python3 evaluation/tools/nlp/fetch_ud.py "$corpus" data
done
python3 scripts/check_names.py names.json
cmp names.json validation/names/names.json
```
