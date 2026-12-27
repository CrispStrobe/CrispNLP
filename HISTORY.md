# Development history

## 27 December 2026

The [initial wrapper](https://github.com/CrispStrobe/CrispNLP/tree/a5d5da2)
uses [CrispEmbed aaa07319](https://github.com/CrispStrobe/CrispEmbed/tree/aaa07319c2e602ce5279d93cc890e6021ba1b510)
and ggml `1954f130d2ba20a40cd026b321edb61603b67906`. It keeps
the five [demo model pins](data/models.tsv) and the original document
serializer. [The training adapters](https://github.com/CrispStrobe/CrispNLP/tree/173dc6f)
extend the pipeline without changing any GGUF. See [training](TRAINING.md)
for splits and exclusions.

[Initial Linux run](https://github.com/CrispStrobe/CrispNLP/actions/runs/52081374612)
and [training run](https://github.com/CrispStrobe/CrispNLP/actions/runs/52081616292)
were queued at the first check. The next workflow requests Linux ARM64.
No linguistic score was inferred from the queue or from the earlier POS audit.
