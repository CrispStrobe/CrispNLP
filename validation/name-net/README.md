# Arabic proper names from a small neural classifier

The [component POS comparison](../component-pos/README.md) found 2,746 PUD cases where both taggers gave the same wrong answer. This experiment adds an independent source of name evidence. The general Arabic GGUF is frozen. The optional classifier can supply PROPN on a word tagged X or NOUN even when the contextual word tagger offers no such alternative.

## Results with adjectives preserved

Keep this option experimental. The [paired results](names.json) compare name resolution alone with the same configuration plus the neural classifier. These F1 scores require the correct byte interval and POS tag. The last column gives the paired 95% interval for the difference in percentage points.

| Evaluation | Existing names | With classifier | Fixed | Lost | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| PUD components | 77.76% | 78.21% | 126 | 34 | +0.307 to +0.618 |
| PUD with learned splits and POS selection | 79.46% | 79.94% | 132 | 34 | +0.334 to +0.645 |
| PADT components | 90.66% | 89.61% | 0 | 280 | −1.304 to −0.814 |
| IAHLT written words | 66.98% | 67.05% | 5 | 3 | Five articles |

Leave both name options off for PADT. Its [native component score](../names/README.md) is 92.80%. With the learned splitter and component POS selector, keeping names off yields [95.36%](../component-pos/README.md). The treebank rarely uses PROPN.

On the 238 screened IAHLT entity test documents, 68 of 79 scored additional written predictions fell within annotated mentions. Another 6 changes had no scored label. The IAHLT row in the table uses separate human POS labels on 2,980 words.

### Distance to 95%

On PUD the general model's unchanged boundaries cap component F1 at 93.39%. With learned splits the ceiling is 95.62%. At those boundaries, exceeding 95% requires at least 19,514 correct tags on 19,640 matched spans. The classifier combination reaches 16,420, leaving a gap of 3,094. Improving both segmentation and contextual POS remains necessary for a robust margin on new documents.

## Initial experiment

The [first version](https://github.com/CrispStrobe/CrispNLP/tree/01585fd5fb222f84e75a036624e62e644e67efb2) could also replace adjectives. In the [initial comparison](initial.json), PUD component F1 with the general model and name resolution rose from 77.76% to 77.86%. Its paired 95% interval for the difference was −0.035 to +0.239 percentage points. The errors depended strongly on the original tag.

| Tag changed to PROPN | Fixed | Lost | Still wrong | No matching reference |
| --- | ---: | ---: | ---: | ---: |
| NOUN | 126 | 34 | 3 | 11 |
| ADJ | 4 | 76 | 3 | 1 |

A modifier can belong to a person or place mention and still be an adjective. We therefore tried preserving adjectives with exactly the same trained file and thresholds. **The PUD comparison is exploratory.** Its intervals describe variation among documents and do not account for choosing this rule after seeing the table. The other evaluation panels have also been inspected before. Independent confirmation needs fresh POS labels, for example from [blind review of the CrispFolio news packet](../press/README.md).

## How to read the results

The baseline in each comparison already uses `--resolve-names`. It can promote X on an exact native person or location span. The second run adds `--name-model FILE`. Both runs use the same component intervals. The learned split comparison additionally uses the fixed [PADT splitter](../learned-splits/README.md) and [component POS selector](../component-pos/README.md) in both arms. Only this last comparison needs the separately trained PADT models.

For PUD and PADT, joint F1 requires an exact UTF-8 start, end and component UPOS. A spelling-changing reference range has no literal component labels. The scorer masks predictions fully contained in it. The [IAHLT reviewed POS comparison](../surface-names/README.md#evaluation) measures written words from five articles. These previously inspected panels do not establish precision on unseen genres. The paired intervals resample 397 PUD or 69 PADT document IDs with replacement 2,000 times, using seed 1701. The scorer compares the same resampled documents in both arms.

## Training evidence and limits

The Israeli Association of Human Language Technologies (IAHLT) provides [Arabic named entity annotations](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned reader](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/tools/nlp/arabic_name_candidates.py) removes the reserved POS articles. It retains sentences of 4 to 64 words and assigns a positive label to words contained in person, geopolitical entity or location mentions. It masks ambiguous or partial overlaps. A common word inside a multiword place name can be a positive example. This is weak POS supervision.

The [offline preparation](../../scripts/check_name_net.py) excludes repeated sentences and normalized sentence or five-word matches with the evaluation forms. Validation excludes earlier training documents and overlaps. The entity test excludes both earlier splits. The general GGUF has prior exposure to IAHLT training text and entity labels. Earlier work used validation to choose its entity thresholds. The screen only controls what enters the new classifier.

[Arabic PUD and PADT credits](../names/README.md#evaluation-design) and [reviewed IAHLT terms](../surface-names/README.md#evaluation) apply. The test forms are used for exclusions. No test POS labels enter the neural fit or calibration. The final decoding rule was informed by the initial PUD scores. The standalone training recipe fits no parameters from PADT. Keep the PADT-trained auxiliary models in the full evaluation separate under their own terms.

## Fit and reproducibility

The trainer used 79,999 sampled words and extracted 45,535 labelled examples. It indexed 66,175 spellings from the screened training rows. Of 12,528 validation words, 7,224 supplied usable labels and features. No additional X prediction qualified. The pooled NOUN and ADJ threshold was 0.718124807. Of 102 additional validation proposals before the adjective check, 87 fell inside a labelled mention. The experiment uses a different support and precision requirement from the [earlier dictionary study](../name-context/README.md).

The [guarded rebuild](rebuild.json) verified 103 inputs with 2,030 written tokens, including 12 new promotions. The checker compared JSON and CoNLL-U spellings, tags and offsets, required the component and written decisions to agree and checked that native tokens and entities stayed unchanged. It also checked disabled extensions and rejected incompatible CLI flags.

The uncompressed file is 2,511,533 bytes. The [first rebuild](initial-rebuild.json) reproduced the training input digests, calibration and SHA-256 shown below. The trained model contains spelling counts. Retain the IAHLT credits when sharing it. The model file is separate from the published GGUF.

```text
716fb5dfe5bba4709efd7fd8533e38945e562fd7c0a356d679c7d6153f9ef9e5  ar.names
```

## C++ model

[Training and inference](../../src/name_net.cpp) use 8,192 hashed feature buckets, 12 tanh units and a sigmoid output. Features include neighboring forms and tags, the predicted dependency relation and head POS, predicted entity types, prefixes, endings, and document frequencies. The spelling index strips Arabic vowel marks and elongation, normalizes initial or internal alif waṣla, and counts each spelling at most once per document and polarity. A training example subtracts its own document's counts. The neural fit uses a deterministic sample of up to 80,000 written tokens, six passes of stochastic gradient descent and seed 781.

A separate sample of up to 32,000 validation words sets two thresholds, one for X and one for NOUN and ADJ together. Already covered X predictions are excluded. At each distinct score the trainer checks for at least 20 additional predictions with at least 85% annotated name membership. It maximizes supported predictions, favoring a higher threshold on ties. A cutoff of 2 disables that group. The thresholds measure membership in annotated mentions. They are not estimates of POS precision.

The decoder preserves a written adjective and rejects any segmented candidate with an adjective component. The component view projects a word-level decision only when a single eligible component can carry it. It keeps clitics, parent indices and source bytes intact. JSON and CoNLL-U use the written reading. The native document and entity predictions stay unchanged.

## Reproduce

Use the [README build and models](../../README.md#get-started) in a fresh checkout of [4e25fe8](https://github.com/CrispStrobe/CrispNLP/tree/4e25fe889d43c32378ecd2ef5c556bbc7f0a0074) to match the reported source checksums. The C++ trainer and CLI have no Python runtime dependency. The evaluation and data preparation scripts use Python 3.10+, gguf 0.17.1, PyTorch, NumPy, SciPy and requests.

```sh
set -eu
bash scripts/parity.sh
python3 tests/components.py
python3 tests/fallback.py
git init -q evaluation
git -C evaluation remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C evaluation sparse-checkout init --cone
git -C evaluation sparse-checkout set tools/nlp tools/arabic_nlp docs/validation/nlp/arabic-single-pass
git -C evaluation fetch --filter=blob:none --depth=1 origin 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
git -C evaluation checkout --detach 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
export PYTHONPATH="$PWD/evaluation/tools/nlp:$PWD/evaluation/tools/arabic_nlp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for corpus in ar_pud padt; do
  python3 evaluation/tools/nlp/fetch_ud.py "$corpus" data
done
```

To build the standalone name model and check the JSON, CoNLL-U and component CLI outputs, run the following. The reader downloads the pinned IAHLT files as needed.

```sh
python3 scripts/export_name_net.py out/name-net
build/crispnlp analyze ar --model inputs/ar.gguf --resolve-names \
  --name-model out/name-net/ar.names --format components 'سافر محمد من دمشق إلى بغداد.'
```

For the full paired evaluation, review the [Arabic news research terms](../../data/CORPORA.md#arabic-news-research) first. The script recreates the restricted auxiliary models and verifies their archived digests. It keeps them out of the neural export.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_name_net.py names.json
```
