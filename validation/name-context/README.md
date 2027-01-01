# Extending Arabic name resolution beyond X

The [native POS head study](https://github.com/CrispStrobe/CrispEmbed/blob/1d07fc2a1a99074302976d44f18b9e52ee05ae2a/docs/validation/nlp/arabic-native-pos/README.md) identified Arabic PUD proper names tagged X or NOUN as a major source of error. The [existing component option](../names/README.md) handles some X cases. This experiment asks whether we can also relabel NOUN or ADJ as PROPN with reliable evidence.

## Decision on 1 January 2027

**Retain the X-only name option.** None of the 16 contextual cells passed. Requiring repeated spelling evidence made the proposals much rarer. All 13 labelled validation proposals fell inside an annotated name, below the minimum support of 30 examples. No dictionary ships with the model. The absence of a selected rule means there is no new POS benchmark claim.

| Evidence for a NOUN or ADJ | Validation inside / labelled | Test inside / labelled |
| --- | ---: | ---: |
| Native PER or LOC, all contextual cells pooled for diagnosis | 86 / 116 | 65 / 95 |
| Repeated training evidence, excluding native organizations | 13 / 13 | 5 / 5 |
| Repeated training evidence and native PER or LOC | 13 / 13 | 3 / 3 |

Two further contextual proposals on each split were masked. The lexicon contained 1,157 spellings. The screened validation sample retained 12,500 words in 548 sentences from 298 documents. Test retained 7,674 words in 389 sentences from 225 documents. The [machine-readable results](namefit.json) give separate per-cell and overlap counts, input digests and the validation decision digest. Test counts for rejected policies are diagnostic only. A larger **independent** modern Arabic panel with token-level POS labels would be more informative than relaxing the support requirement.

## Source and split

The Israeli Association of Human Language Technologies released the [cleaned Arabic IAHLT named entity data](https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/tree/f3b43f40dcef6ea30c46aee455ede12f8333601a) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [pinned preparation code](https://github.com/CrispStrobe/CrispEmbed/blob/08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6/tools/nlp/arabic_name_candidates.py) removes five reserved POS articles and keeps sentences of 4 to 64 words. Validation excludes training documents and sentences that match a normalized training sentence or five-word sequence. Test excludes documents and shared passages from both earlier splits. The native entity weights already used the training data and the decoder thresholds used validation.

We pass space-joined sentences to the C++ CLI and use exact byte alignment. A positive token lies inside an annotated person or place. Other supported tokens are negative. Ambiguous or unaligned targets are masked. This proxy includes common nouns inside multiword places and cannot establish POS accuracy. The smaller screened panels differ from the earlier all-record [name check](../names/README.md).

## Decision rule

Only unsplit NOUN or ADJ tokens with at least three Arabic letters and no other characters after stripping marks and elongation qualify. Exclude native organizations. Both experiments require at least 30 labelled proposals, 90% mention membership and a 95% Wilson lower bound of at least 80% on validation. The bound is a selection heuristic. Tokens within a document can be correlated.

1. For a native PER or LOC span, group proposals by POS, entity type, a written definite article prefix and whether an adjacent token has the same entity type in this sentence. The four binary features define cells 0 through 15 in that order from high to low bit. Each cell qualifies independently.
2. Count positive and negative training documents for each spelling, at most once per document and polarity. Keep spellings with at least three positive documents and at least 19 positives per negative. Cell 16 uses that dictionary. Cell 17 additionally requires a native PER or LOC span. These two alternatives overlap with the contextual cells. Compare them separately.

The [script](../../scripts/calibrate_names.py) chooses the qualifying policy with the most positive validation examples. It writes and hashes the validation decision before opening the test annotations. The first run checked contextual cells alone. The second adds dictionary evidence and reproduces the first sixteen counts. The same test split was used for both diagnostic runs. No UD or WikiNews labels enter the decision.

## Reproduce

Use the [model download and build instructions](../../README.md#get-started) in a fresh checkout. The Python 3.10+ evaluator uses gguf 0.17.1, PyTorch, NumPy, SciPy and requests.

```sh
set -eu
git init -q evaluation
git -C evaluation remote add origin https://github.com/CrispStrobe/CrispEmbed.git
git -C evaluation sparse-checkout init --cone
git -C evaluation sparse-checkout set tools/nlp tools/arabic_nlp docs/validation/nlp/arabic-single-pass
git -C evaluation fetch --filter=blob:none --depth=1 origin 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
git -C evaluation checkout --detach 08a5bf2d41664a0e26011eaa4ff0c1a7dbe673d6
export PYTHONPATH="$PWD/evaluation/tools/nlp:$PWD/evaluation/tools/arabic_nlp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for part in train val test; do
  curl -fsSL --retry 4 "https://huggingface.co/datasets/HebArabNlpProject/arabic-iahlt-NER/resolve/f3b43f40dcef6ea30c46aee455ede12f8333601a/iahlt_ner_$part.jsonl" -o "$part.ner"
done
python3 scripts/calibrate_names.py namefit.json
cmp namefit.json validation/name-context/namefit.json
```
