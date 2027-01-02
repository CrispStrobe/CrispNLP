# Arabic pronouns, quantifiers and auxiliaries

The [earlier component comparison](../component-pos/README.md) found 398 matched Arabic PUD intervals where the system predicted DET and the reference used PRON. The [PUD pronoun inventory](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-PRON.html) and [PADT determiner inventory](https://universaldependencies.org/treebanks/ar_padt/ar_padt-pos-DET.html) illustrate the difference for forms such as الذي and هذا. A single tag assignment cannot satisfy both conventions.

## Results

**With only the general Arabic GGUF**, use `--resolve-names --pud-tags` for the PUD convention. Component F1 was 80.45% on 1,000 PUD sentences. For the PADT convention leave both options off. PADT uses DET on many of the same words and rarely uses PROPN.

Both columns measure exact byte interval and UPOS F1. The last column gives the paired 95% interval for the difference in percentage points across 397 PUD or 69 PADT document IDs. The five IAHLT articles supply 2,980 reviewed labels. The last four count columns describe only changed tags.

| Panel and other options | Before | With `--pud-tags` | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD components | 74.27% | 76.95% | 624 | 74 | 5 | 2 | 2.41 to 2.94 |
| PUD components with built-in names | 77.76% | 80.45% | 624 | 74 | 5 | 2 | 2.41 to 2.94 |
| PUD components with neural names | 78.21% | 80.89% | 624 | 74 | 5 | 2 | 2.41 to 2.94 |
| PUD with neural names, learned splits and POS selector | 79.94% | 82.87% | 686 | 85 | 6 | 10 | 2.65 to 3.20 |
| PADT components | 92.80% | 90.33% | 21 | 681 | 29 | 1 | −2.80 to −2.18 |
| PADT components with built-in names | 90.66% | 88.19% | 21 | 681 | 29 | 1 | −2.80 to −2.18 |
| PADT with learned splits and POS selector | 95.36% | 92.64% | 29 | 757 | 29 | 4 | −3.05 to −2.41 |
| PUD written words | 62.23% | 64.63% | 528 | 61 | 4 | 0 | 2.14 to 2.65 |
| PUD written words with built-in names | 65.89% | 68.29% | 528 | 61 | 4 | 0 | 2.14 to 2.65 |
| PADT written words | 94.75% | 92.37% | 14 | 572 | 29 | 0 | −2.72 to −2.05 |
| PADT written words with built-in names | 92.25% | 89.88% | 14 | 572 | 29 | 0 | −2.72 to −2.05 |
| IAHLT written words | 64.77% | 65.91% | 34 | 0 | 24 | 11 | Five articles |
| IAHLT written words with built-in names | 66.98% | 68.12% | 34 | 0 | 24 | 11 | Five articles |

The [general model](general.json), [general model with built-in names](standalone.json) and [additional trained models](extended.json) each have a separate report. Neural names require the built-in name resolver. No name options were enabled on the learned PADT comparison.

### Which rules helped?

Each cell shows fixes / losses for the general GGUF alone.

| Change | PUD components | PADT components | IAHLT written words |
| --- | ---: | ---: | ---: |
| AUX → PART | 45 / 0 | 1 / 61 | 9 / 0 |
| DET → PRON | 351 / 0 | 0 / 448 | 15 / 0 |
| NOUN → DET | 95 / 5 | 0 / 92 | 3 / 0 |
| VERB → AUX | 133 / 69 | 20 / 80 | 7 / 0 |

Of the 74 lost PUD components, 69 came from treating verbs as auxiliaries. An independent comparison should distinguish lexical from auxiliary uses of these verbs in context. The different treatment of DET accounts for 448 losses on PADT.

With all extra models on PUD, 17,021 components match both interval and tag. At these boundaries, 19,514 are needed to exceed 95%. The gap fell from 3,094 to **2,493**. Among the remaining tag errors on matched spans, 363 X and 350 NOUN predictions should be PROPN, and 290 ADJ predictions should be NOUN. Improving boundaries also matters because even perfect tagging of these spans would yield only 95.62% F1.

## What changes

The [C++ projection](../../src/document.cpp) is opt-in. The general GGUF and its native output stay fixed. These four decisions cover part of the PUD convention. They use the predicted tag and the component or written spelling, ignoring combining marks and elongation and normalizing alif waṣla.

| Input | Output | Context |
| --- | --- | --- |
| DET | PRON | Selected demonstrative, relative and interrogative forms. The definite article and ambiguous ما stay unchanged. |
| NOUN | DET | A [quantifier](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-DET.html) such as كل before a noun, proper noun, split definite article, prepositional من or a pronominal suffix in the same word. Context stops at a sentence boundary. |
| VERB | AUX | Selected [forms of كان and ليس](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-AUX.html). Lexical uses can be mistagged. |
| AUX | PART | The [particles](https://universaldependencies.org/treebanks/ar_pud/ar_pud-pos-PART.html) قد, س and سوف. |

In component output the projection runs after optional splitting, name decisions and component POS selection. It preserves parents, text and UTF-8 byte spans. It reads the next component before any PUD projection on that component. A future prefix can qualify separately after a split.

For a written reading, the same rules see the entire written word and the following native token. They do not inspect an internal suffix. A supplied POS tagger or a name decision takes precedence. A changed tag is passed to the existing morphology and noun chunk stages. Later context and joint models can revise it. Disabling extensions disables the written override.

## Scope of the comparison

The published PUD tag inventories and the earlier PUD confusion counts informed this rule design. These are exploratory measurements of agreement on **previously inspected** references. No new weights were fitted to the test sentences. A gain under this convention does not establish improved accuracy for other corpora, new genres, dependency parsing or vowel restoration.

The [scorer](../../scripts/check_pud_tags.py) requires exact start byte, end byte and UPOS. It rechecks each baseline against its archived counts. In a pair the only new flag is `--pud-tags`. The scorer verifies every changed field against the four allowed POS transitions, checks source offsets and reproduces the change in correct labels from fixes minus losses. Intervals use 2,000 paired document resamples with seed 1701. They describe sampling variation on each panel and omit uncertainty from designing the rules.

The [Arabic UD credits and masks](../names/README.md#evaluation-design) and [IAHLT written evaluation](../surface-names/README.md#evaluation) apply. The [neural Arabic name model](../name-net/README.md) uses IAHLT mention supervision. The [learned split model](../learned-splits/README.md) and [POS selector](../component-pos/README.md) use the separate PADT research inputs. The general run needs none of these additional models.

## Reproduce

Use [386c650](https://github.com/CrispStrobe/CrispNLP/tree/386c6508b7ca515916cfccf1b8ed311720901909) to reproduce the archived source checksums. Follow the [build instructions](../../README.md#get-started) and the first shell block in the [Arabic name evaluation setup](../name-net/README.md#reproduce) to install the pinned evaluation tools, set the Python path and retrieve both UD references. The scorer retrieves the pinned IAHLT POS panel as needed. Run from the repository root.

```sh
python3 scripts/check_pud_tags.py general.json
python3 scripts/check_pud_standalone.py standalone.json
```

For the additional comparisons review the [Arabic news research terms](../../data/CORPORA.md#arabic-news-research) first. This command rebuilds the auxiliary models and verifies their archived training results before scoring.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_pud_tags.py --extended extended.json
```
