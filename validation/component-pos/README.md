# Choosing component POS tags after segmentation

The [learned split view](../learned-splits/README.md) keeps the native POS tag when the expansion model agrees with its boundaries. This experiment asks when the expansion model has a better contextual tag for the same text. Changing a tag cannot recover a missed interval. Both runs use the same GGUF, the same clitic model and the same learned partition.

## Results

All scores require the correct UTF-8 start, end and POS. The [Arabic report](ar.json) and [Hebrew report](he.json) include changed tags, remaining errors and fold results. Both runs for each panel used identical component boundaries.

| Test panel | Before | With selector | Fixed | Lost | Still wrong after a change | Unscored changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic PADT | 95.21% | **95.36%** | 69 | 29 | 2 | 1 |
| Arabic PUD with name resolution | 79.38% | **79.46%** | 43 | 27 | 14 | 1 |
| Modern Hebrew HTB | 83.02% | **84.86%** | 275 | 74 | 21 | 19 |

On PADT the paired 95% bootstrap interval for the gain was **+0.080 to +0.224 percentage points** across 69 document IDs. On PUD it was **−0.005 to +0.168 points** across 397 IDs. That interval includes zero, so the small PUD improvement is uncertain. HTB lacked document IDs for this check. These intervals describe the difference. The PADT point estimate on a reused panel does not meet the [independent acceptance criteria](../../PLAN.md#acceptance-criteria).

Arabic calibration retained 899 development sentences after removing seven fragment overlaps with test and three duplicates. There were 407 eligible disagreements. The detailed model with minimum support four won by three net fixes in one half and zero in the other. The 1,339-byte file accepted 22 rules. Hebrew retained all 616 development sentences and 547 disagreements. The tag pair alone with minimum support four won by 138 and 122 net fixes. Its 313-byte file accepted 19 rules. The file sizes exclude the clitic model and GGUF.

## How much can choosing between two tags recover?

The following counts cover only baseline POS mistakes on correctly bounded reference components. The last column assumes the correct choice on every disagreement, including those outside the selector's allowed choices.

| Panel | Same wrong tag | Different wrong tags | Alternative correct | No alternative | Best possible joint F1 with these choices |
| --- | ---: | ---: | ---: | ---: | ---: |
| PADT | 492 | 97 | 496 | 7 | 97.06% |
| PUD | 2,746 | 438 | 140 | 10 | 80.07% |
| HTB | 635 | 105 | 535 | 0 | 87.91% |

On PUD, even perfect selection would fix only 140 of 3,334 POS errors at matched intervals. After selection, 482 predicted NOUN and 363 predicted X components carry reference PROPN. Another 398 predicted DET components carry reference PRON. New supervision should distinguish these labels in context and document the intended annotation convention. The counts come from test diagnostics and supplied no training rules.

## Calibration

The [C++ trainer](../../src/morphology.cpp) reconstructs each sentence from CoNLL-U spellings and spacing. It runs the normal analyzer on that text. Reference tags contribute only at matching byte intervals. A multiword range that restores or deletes letters has no literal reference labels. Both training and inference require identical ordered forms across the entire predicted group.

A proposal must come from a known word in the clitic decoder's dictionary. This includes contextual choices among known analyses. Suffix guesses cannot replace a tag. Missing tags, punctuation and symbols stay unchanged. The selector preserves PROPN and cannot introduce X. Arabic name resolution runs before the selector and an explicitly requested nominal reading takes precedence.

The [selector](../../src/component_pos.cpp) counts disagreements for each original and proposed UPOS pair. An example scores +1 if the proposed tag alone matches, −1 if the original alone matches and zero if neither matches. A rule needs at least three net fixes and a net gain of at least one quarter of its support. A specific rule with enough support can block a more general one.

* The first candidate uses only the ordered pair of tags. The second checks the exact spelling, the native dependency relation of the written parent and the component's position in the group before falling back to the pair. The first key with enough observations decides.
* Each candidate is tried with minimum support of eight and four. The C++ trainer assigns the sentence by the high bit of the 64-bit FNV-1a hash of the reconstructed UTF-8 text. It fits on one half and evaluates on the other, then reverses direction.
* A setting needs positive total net fixes and no net loss on either half. Ties keep the earlier setting, testing support eight first and the simpler model first at each support. The selected setting is refitted on both halves. If no setting qualifies, the model makes no changes.

The [evaluation script](../../scripts/check_component_pos.py) uses PADT development for Arabic and pooled Knesset and Wiki development for Hebrew. Before fitting it excludes empty examples, normalized exact test matches, test fragments of five consecutive words and repeated calibration sentences. Test text is used for exclusion only. The [earlier splitter training and source terms](../learned-splits/README.md#arabic-sources) still apply. The test panels have been inspected in earlier studies. The calibration halves are sentence groups and can share documents.

## Measurement

Each comparison reproduces the [previous Arabic](../learned-splits/learned.json) or [Hebrew](../learned-splits/hebrew.json) baseline and verifies the entire output except UPOS. A changed tag must match the independent JSON expansion on that interval. Both PUD runs use name resolution. Both PADT runs keep it off. Masking and byte alignment follow the [earlier scoring procedure](../learned-splits/README.md#reading-the-comparison).

The diagnostic ceiling gives the best possible joint F1 with an oracle choosing between the original and expanded tags at fixed boundaries. It even accepts suffix guesses and other proposals that the runtime would reject. It uses reference labels only for counting. The remaining confusion counts are ordered as predicted tag followed by reference tag. When every sentence has a source document ID and at least two IDs exist, the script resamples documents 2,000 times with seed 1701 to estimate a paired interval for the F1 difference. Otherwise it leaves the interval empty.

## Reproduce

For byte-identical receipts use [36c2072](https://github.com/CrispStrobe/CrispNLP/tree/36c207237cdac38e425f582de392e10aeb3c0f87), since the comparison records the runtime source digest. Use the [build and evaluation setup](../learned-splits/README.md#reproduce) from this change. Use the same evaluation tools, models and Python environment. Run the following in a fresh checkout after reviewing the data terms. Each recipe recreates the auxiliary model and checks it against its archived digest. Only aggregate outputs are tracked. Keep the PADT model and calibration files outside public archives.

```sh
set -eu
bash scripts/fetch.sh padt
python3 evaluation/tools/nlp/fetch_ud.py padt data
python3 evaluation/tools/nlp/fetch_ud.py ar_pud data
python3 scripts/check_component_pos.py ar ar.json
cmp ar.json validation/component-pos/ar.json
```

For modern Hebrew use the same setup and run the following.

```sh
set -eu
bash scripts/fetch.sh he-training
bash scripts/fetch.sh lemma
bash scripts/fit_hebrew_splits.sh
python3 evaluation/tools/nlp/fetch_ud.py he_htb data
python3 scripts/check_component_pos.py he he.json
cmp he.json validation/component-pos/he.json
```
