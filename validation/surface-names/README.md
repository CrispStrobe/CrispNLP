# Arabic names on written tokens

The component resolver has an [earlier evaluation on literal clitics](../names/README.md). Here the target is one POS tag per **written token**, including words with attached clitics. For a token tagged X, the general Q8 must supply a person or place label at its exact byte interval. When a token has several literal components, exactly one must be X. The eligible component must contain only Arabic letters after stripping marks and elongation, with at least two letters. The written reading then receives PROPN. Native tokens, offsets, dependency heads and entity predictions stay unchanged.

## Results

A match requires the correct UTF-8 start, end and UPOS. The [counts and source revisions](surface.json) give F1 as twice the number of matches divided by the sum of predicted and reference words after masking. Token boundaries were identical across settings.

| Test panel | Reference words | Default F1 | Resolve names F1 | Fixed | Lost | Still wrong | Masked or unaligned changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic PUD | 20,747 | 62.23% | 65.89% | 713 | 0 | 33 | 34 |
| IAHLT morphology | 2,980 | 64.77% | 66.98% | 66 | 0 | 23 | 2 |
| Arabic PADT | 23,537 | 94.75% | 92.25% | 3 | 591 | 48 | 3 |

On PUD, 713 of 746 changes with a matching reference interval corrected a name. Boundary F1 stayed at 80.90%, so even perfect tags on those intervals would fall short of 95% joint F1. On IAHLT, **all 66 corrections came from one of the five articles**. On PADT, 591 of the 642 scored changes replaced a correct X. Leave the option off for that convention. The table counts only changes between settings in its last four columns.

## Evaluation

The [checker](../../scripts/check_surface_names.py) runs ordinary JSON, JSON with name resolution, both component views and resolved CoNLL-U. It verifies every changed token against the corresponding component, compares complete native documents and checks the spelling, tag and original byte interval of every CoNLL-U word. Both UD baselines must reproduce the archived [released raw surface counts](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/docs/validation/nlp/arabic-single-pass/scores.json). No labels enter a fit.

* The [IAHLT morphology test](https://github.com/IAHLT/Arabic-Morphology-IAHLT/tree/2ce98cc1671ceac70e6db0af37068f3ca393e64c) by the Israeli Association of Human Language Technologies contains reviewed POS annotations from five articles under CC BY-NC-SA 4.0. The [pinned reader](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/tools/nlp/arabic_name_candidates.py) aligns repeated annotations, omits records with inconsistent word boundaries and masks fused groups and disputed tags. We join supplied forms with spaces before raw tokenization. This panel assesses actual POS labels, distinct from [mention membership](../name-context/README.md). It is too small for a general news accuracy estimate.
* [Arabic PUD and PADT credits](../names/README.md#evaluation-design) apply here as well. Use the original text of each alignable test sentence and the archived projection to a single tag per written word. All three comparisons use full eligible panels. The earlier training replay overlap screen is not applied.

## Reproduce

Use the [README build and models](../../README.md#get-started) in a fresh checkout of [b2f8d2c](https://github.com/CrispStrobe/CrispNLP/tree/b2f8d2c63c8d28452c3f09e7b3d9c589fbc777f3). The receipt includes a checksum of the C++ source at that revision. Scoring requires Python 3.10+, gguf 0.17.1, PyTorch, NumPy, SciPy and requests. Runtime analysis uses C++ and the existing Arabic model only.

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

for corpus in ar_pud padt; do
  python3 evaluation/tools/nlp/fetch_ud.py "$corpus" data
done
python3 scripts/check_surface_names.py surface.json
cmp surface.json validation/surface-names/surface.json
```

## Which word boundaries match the reference?

The [boundary audit](boundaries.json) keeps the **same reference words** as the written POS table above and changes only the model output. In particular, PADT still groups clitics into surface words. Its component scores here differ from the [evaluation against annotated components](../names/README.md).

| Fixed reference | Written boundary F1 | Component boundary F1 | Spans recovered | Spans lost | Component POS F1 | Component POS F1 with names |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arabic PUD | 80.90% | 93.39% | 3,520 | 158 | 74.27% | 77.76% |
| IAHLT morphology | 100.00% | 98.30% | 0 | 34 | 63.90% | 66.10% |
| Arabic PADT | 99.97% | 83.83% | 0 | 2,649 | 79.80% | 77.56% |

On PUD, 4,969 missed reference spans fell inside a larger native token and 15 covered fragments. Splitting recovered 876 noun spans, 788 adpositions, 655 pronouns and 612 coordinating conjunctions among the 3,520 recovered spans. It broke 67 proper names among the 158 losses. Even after resolving names, 3,201 of the 19,125 matched component intervals had the wrong POS. Splitting and tagging both need improvement to reach 95% joint F1.

On PADT, only three eligible written spans were missing. Splitting could recover none of them and broke 1,460 noun spans alone. On the five IAHLT articles, every eligible reference word already had a matching native interval. These are differences between annotation conventions. Select the output contract before evaluating on a new collection.

To reproduce the audit, use a checkout containing the [audit script](../../scripts/check_surface_boundaries.py) and the same build, data and Python environment as above. The script verifies the written baseline, checks that name resolution preserves intervals and accounts for every gain and loss by reference tag.

```sh
python3 scripts/check_surface_boundaries.py boundaries.json
cmp boundaries.json validation/surface-names/boundaries.json
```
