# Calibrating Arabic names on proposals the decoder can use

The [paired classifier](../name-pair/README.md) learns name evidence for both common nouns and unknown words. Its original threshold search pooled adjectives with nouns. The decoder already protected adjectives. That meant some examples determining whether a threshold cleared 85% could never change a prediction.

The optional `train-name-net` flag `--projectable` applies the [written decoder's eligibility check](../../src/document.cpp) during validation. An unsplit word needs native NOUN or X. A literal split needs a unique eligible component of at least two normalized characters and no adjective. For an X parent this component must also be X. The original filter still excludes X words covered by native PER or LOC. The screen uses the native partition. A separately learned splitter can change the partition later.

The [C++ trainer](../../src/name_net.cpp) retains all the earlier fitting examples, including adjectives. Replacing just the threshold line in each recalibrated 80k network must recover the archived SHA-256 of that network, and combining the recovered networks must reproduce the archived pair. This isolates threshold changes from changes to the learned parameters. The old CLI syntax and C++ signature keep their previous behavior.

## Selection

Each training budget applies per network. The noun classifier uses person, geopolitical entity and location supervision. The X classifier includes organizations and facilities. Both use the same screened validation sample of 12,528 words. The [rebuild script](../../scripts/check_projectable_names.py) picks the threshold with the most positive validation examples among cutoffs with at least 20 proposals and at least 85% mention membership. It selects a budget separately for each classifier by positive count, then fewer accepted proposals and finally the smaller budget. The selected model hashes are recorded before comparing POS labels. A positive means the word falls within a mention. Multiword names can contain words that retain common noun readings.

The [complete report](projectable.json) includes a digest of the decision before scoring. The sampled training sets contain 3,454 and 10,484 sentences, respectively. All four networks used 6,064 labeled validation examples after filtering. Of these, 4,640 were eligible nominal examples, down from 5,800. The additional X decisions stayed at 881 eligible examples after excluding the original built-in name predictions.

| Classifier | Training words | Accepted | Inside mentions | Cutoff |
| --- | ---: | ---: | ---: | ---: |
| NOUN | 79,999 | 91 | 78 | 0.718124807 |
| NOUN | 239,999 | 97 | 84 | 0.577294052 |
| X | 79,999 | 206 | 176 | 0.406246871 |
| X | 239,999 | 209 | 178 | 0.388294488 |

**The 80k recalibration changed neither active cutoff.** Filtering removed 11 accepted nominal validation cases, nine inside mentions. The validation report now describes 78/91 predictions that can be used, compared with 87/102 before filtering. The rebuilt pair reproduced both PUD baselines with zero changed tags. Selection preferred the larger fit for both classifiers.

## Effect of the larger training sample

Each row compares the original pair with the selected 240k pair. Joint F1 requires exact source bytes and POS. The paired 95% intervals are in percentage points, from 2,000 document resamples. Five articles provide too little support for a reliable IAHLT interval.

| Panel | Original | Larger | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD components | 79.04% | 79.05% | 26 | 23 | 14 | 6 | −0.052 to +0.084 |
| PUD with context and learned models | 84.96% | 84.98% | 28 | 24 | 13 | 2 | −0.051 to +0.090 |
| PADT components | 89.23% | 89.15% | 30 | 53 | 21 | 4 | −0.174 to +0.004 |
| IAHLT written words | 67.18% | 66.95% | 1 | 8 | 1 | 0 | Five articles |

**Keep the original noun classifier.** The [follow-up comparison](../union-names/README.md) isolates the unknown-word decision. On PUD with `--pud-tags=context`, learned splits and component POS selection, the X changes gained 11 net correct tags, but noun changes lost seven. On IAHLT the additional noun proposals lost seven correct tags without fixing any. The net effect of the X changes there was zero. In 238 screened entity test documents, the number of additional NOUN proposals inside mentions rose from 68/79 to 70/87. For X it rose from 131/153 to 132/153. These counts exclude unscored proposals and measure membership only.

The [Al-Ansari reference](../passage-pos/README.md) measures accuracy on matched spans. The two classifiers use the same boundaries, with no PUD or nominal context changes.

| Panel | Common spans | Original | Larger | Fixed | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Classical components | 6,266 | 81.10% | 81.15% | 12 | 9 |
| Modern components | 6,471 | 84.87% | 84.84% | 0 | 2 |
| Classical words | 3,914 | 75.60% | 75.70% | 12 | 8 |
| Modern words | 4,628 | 82.71% | 82.67% | 0 | 2 |

## Reproduce

Use [5bfcc70](https://github.com/CrispStrobe/CrispNLP/tree/5bfcc7091b6edefa4e569f0001f6be6c8d94bd81) to match the archived C++ training source checksum. Use the first shell block in the [Arabic name recipe](../name-net/README.md#reproduce) for data preparation. The [IAHLT source and exclusions](../name-net/README.md#training-evidence-and-limits), [UD and news credits](../surface-names/README.md#evaluation) and [passage terms](../passage-pos/README.md#reproduce) apply. The general GGUF has prior exposure to IAHLT. The evaluation panels have been inspected before, so treat the comparisons as exploratory. The [standalone rule check](../name-links/README.md) needs only the GGUF.

```sh
curl -fsSL --retry 6 https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip -o arabic-audit.zip
python3 scripts/check_projectable_names.py out/projectable
```

For the complete comparison including the PADT-trained models, review the [research terms](../../data/CORPORA.md#arabic-news-research) and run the following in place of the last command.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_projectable_names.py out/projectable --extended
```

The program writes the selected model to `out/projectable/chosen.names` and restores the control as `out/projectable/original.names`. The two independent training processes use separate directories. To train a single network from the prepared files, run the following from the repository root.

```sh
build/crispnlp train-name-net ar inputs/ar.gguf out/projectable/nominal/80000/train.tsv \
  out/projectable/nominal/80000/val.tsv --projectable > ar.nominal.names
```
