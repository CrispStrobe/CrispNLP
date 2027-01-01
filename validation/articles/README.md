# Arabic definite articles in component output

The general Q8 usually leaves the article attached to a noun, as in Arabic UD. QCRI WikiNews and NoorGhateh give it a separate tag. The [CrispEmbed comparison](https://github.com/CrispStrobe/CrispEmbed/blob/071c68d0aca51b557987cfceafe1bdd0be29bae1/docs/validation/nlp/arabic-literal-selection/README.md#align-the-determiner-convention) showed how much this convention matters by changing the reference projection. Here both runs use the same published evaluation scripts and fixed reference spans. Only the C++ predictions change.

## Results on 1 January 2027

| Panel | C++ component view | Exact span F1 | Span and tag F1 | Words with every span correct | Words with every span and tag correct |
| --- | --- | ---: | ---: | ---: | ---: |
| [WikiNews](wikinews.json) | Native | 62.25% | 49.46% | 11,056 / 16,480 | 8,271 / 16,480 |
| WikiNews | Split articles | 90.89% | 78.45% | 15,096 / 16,480 | 12,136 / 16,480 |
| [NoorGhateh](noorghateh.json) | Native | 64.02% | 57.36% | 168 / 261 | 142 / 261 |
| NoorGhateh | Split articles | 89.83% | 83.69% | 233 / 261 | 207 / 261 |

Each F1 is twice the matching component count divided by the sum of predicted and reference component counts. A component needs an exact UTF-8 byte interval. The tagged measure also requires a compatible label under each panel's own mapping. Compare the two views **within** a panel.

* [QCRI WikiNews](https://github.com/CrispStrobe/CrispEmbed/blob/071c68d0aca51b557987cfceafe1bdd0be29bae1/docs/validation/nlp/arabic-wikinews/README.md) has 24,393 scored components in 669 windows. The scorer retains 16,480 of 18,300 words and groups some tags, including NOUN and PROPN. This full panel includes 18 windows with a five-word overlap in the earlier POS replay. The results here use the archived `all` split.
* [NoorGhateh](https://github.com/CrispStrobe/CrispEmbed/blob/071c68d0aca51b557987cfceafe1bdd0be29bae1/docs/validation/nlp/arabic-noorghateh/README.md) has 435 scored components in ten windows. The scorer masks 46 spellings that differ from their slices and six unparsed words. Tags are nominal, verbal or particle. The [CC BY 4.0 sample by Behrouz Minaei-Bidgoli](https://zenodo.org/records/18138582) contains 313 words from one work of jurisprudence.

## Which words changed?

| Panel | Fixed boundaries | Lost boundaries | Fixed boundaries and tags | Lost boundaries and tags |
| --- | ---: | ---: | ---: | ---: |
| WikiNews | 4,042 | 2 | 3,866 | 1 |
| NoorGhateh | 65 | 0 | 65 | 0 |

Each column compares complete written words. A fix goes from incorrect to correct on the stated measure, and a loss goes in the other direction. The JSON omits zero counts.

With article splitting, 1,384 WikiNews words still have a boundary error. Another 2,960 have the right boundaries and at least one wrong tag. Counting only the first wrong tag per such word, the largest groups are reference NOUN predicted as X (995), NOUN predicted as ADP (498) and PART predicted as SCONJ (356). In the small NoorGhateh sample, 28 words have a boundary error and 26 more have a tag error. Ten of those 26 have a nominal predicted as X.

A useful next check is to distinguish names, ordinary nouns and mismatches between tag inventories on independent development data. A global X-to-noun substitution would also affect valid X predictions outside these panels.

## What changes

Use [`--format components --split-articles`](../../README.md#separate-arabic-definite-articles) only for the separate-article convention. The rule considers native NOUN, ADJ, PROPN and NUM components with at least two Arabic stem letters. It recognizes written ال including alif waṣla, or a single ل after a separately tagged preposition ل in the same word. It skips a small set of lexical exceptions. The new DET and the remainder reproduce the exact original spelling and retain the parent token. The remainder keeps its original tag.

There were 4,054 extra DET components on WikiNews and 72 on NoorGhateh across all input words, including masked words. Of these, 4,051 and 65 respectively entered scoring. The option uses the released model unchanged. Neither reference was used for fitting. These measurements describe a convention chosen after inspecting the annotation guidelines and previous results. They cannot establish general POS or vowel accuracy.

## Reproduce

Follow the [build instructions](../../README.md#get-started) including `scripts/fetch.sh models`. The two reference parsers and archived baselines come from a separate evaluation checkout. The C++ runtime stays at the [production pin](../../scripts/fetch-runtime.sh). Use Python 3.10+ with NumPy, SciPy, PyTorch and gguf 0.17.1 for evaluation. Only the CLI is needed for inference.

```sh
bash scripts/parity.sh
python3 tests/components.py
git init -q evaluation
git -C evaluation remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C evaluation sparse-checkout init --cone
git -C evaluation sparse-checkout set tools/nlp tools/arabic_nlp docs/validation/nlp/arabic-wikinews docs/validation/nlp/arabic-noorghateh
git -C evaluation fetch --filter=blob:none --depth=1 origin 071c68d0aca51b557987cfceafe1bdd0be29bae1
git -C evaluation checkout --detach 071c68d0aca51b557987cfceafe1bdd0be29bae1
export PYTHONPATH="$PWD/evaluation/tools/nlp:$PWD/evaluation/tools/arabic_nlp"
curl -fsSL --retry 3 https://raw.githubusercontent.com/kdarwish/Farasa/d1fa27050cee4af81b47b6f39ac671cefb22e049/WikiNews.pos.ref -o WikiNews.pos.ref
curl -fsSL --retry 2 https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content -o noor.xml || curl -fsSL --retry 3 'https://zenodo.org/records/18138582/files/NoorGhateh_wordsxml.xml?download=1' -o noor.xml
python3 scripts/check_articles.py build/crispnlp inputs/ar.gguf evaluation/docs/validation/nlp wikinews WikiNews.pos.ref wikinews.json
python3 scripts/check_articles.py build/crispnlp inputs/ar.gguf evaluation/docs/validation/nlp noorghateh noor.xml noorghateh.json
cmp wikinews.json validation/articles/wikinews.json
cmp noorghateh.json validation/articles/noorghateh.json
```

The [check](../../scripts/check_articles.py) verifies the model and reference digests, requires exact reproduction of every archived native count and score, and rejects changed token spans, broken byte slices or altered stem tags. The two JSON files contain aggregate counts and checksums. The references remain at their original sources.
