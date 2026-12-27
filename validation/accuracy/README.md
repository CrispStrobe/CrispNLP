# How far are we from 95%?

[Native experiment](https://github.com/CrispStrobe/CrispNLP/tree/45f0c607dfbd047ed750448fed0da895c962f57b) · [SHA-256 digests](SHA256SUMS) · [Data and earlier results](../README.md)

## Native pipeline

These are development scores on reconstructed passages from three MACULA
books and the IAHLT Knesset named-entity subset. The input, fixed overlap
exclusions, pinned GGUF and scoring targets are identical across each pair.
There are no inflection packs or external models in these runs.

| Metric | Greek prior | Greek split | Hebrew prior | Hebrew split |
| --- | ---: | ---: | ---: | ---: |
| UPOS | 97.04% | 97.04% | 90.28% | 90.28% |
| Explicit lemma | 89.06% | 92.78% | 76.47% | 87.54% |
| Lemma with identity fallback | 90.01% | 92.97% | 84.99% | 88.89% |
| Exact feature bundle | 82.99% | 91.04% | 61.27% | 70.88% |
| UPOS, explicit lemma and bundle all correct | 81.59% | 84.65% | 60.33% | 65.25% |

[Greek prior](grc.audit.metrics.tsv) · [Greek split](grc.split.audit.metrics.tsv) ·
[Hebrew prior](he.audit.metrics.tsv) · [Hebrew split](he.split.audit.metrics.tsv)

The new model recovers a net 753 Greek and 270 Hebrew explicit lemmas.
To exceed 95% on this panel it still needs 450 more correct Greek lemmas
and 183 Hebrew ones. The joint reading needs 1,787 and 539 respectively.
We count abstentions and misaligned words as misses. The identity row
copies the input on abstention to match the older evaluation. UPOS and
lemmas use 20,244 Greek and 2,439 Hebrew targets. Feature and joint scores
use the 17,265 and 1,810 with annotated features. These exclude punctuation,
symbols, components of multiword ranges and rows without a lemma or POS.
The native analyzer missed ten Hebrew alignments. It aligned every Greek target.

Among the 17,929 Greek and 1,852 Hebrew targets with a whole-form prediction,
lemma accuracy was 99.82% and 99.30%. This covers 88.56% and 75.93% of the
targets. Coverage must accompany any precision claim on that subset.

## Where Stanza helps

The offline comparison supplies Stanza with printed tokens and passage
boundaries. CrispNLP receives reconstructed text and predicts boundaries.
The following diagnostic keeps CrispNLP's whole-form lemmas and uses the
peer's lemma only for aligned words with a suffix guess or no reading.
Unaligned tokens still count as misses. It uses no gold information for
the choice between answers. We chose the experiment after inspecting
the aggregate paired results. Its scores need independent confirmation.

| Development comparison | Words | Native | Stanza | Corrections | New errors | Fallback result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Greek PROIEL, screened](grc-proiel_nocharlm-filtered.paired.tsv) | 17,250 | 92.68% | 90.86% | 1,057 | 26 | 17,019 / 17,250 = 98.66% |
| [Hebrew IAHLTwiki, screened](he-iahltwiki_nocharlm-filtered.paired.tsv) | 2,439 | 87.54% | 93.97% | 209 | 13 | 2,331 / 2,439 = 95.57% |

Recompute the final numerator by adding the native column of
`lemma_lexical` to the peer column of `lemma_other_aligned`. That is
15,242 + 1,777 for Greek and 1,839 + 492 for Hebrew. The peer was consulted
on 1,978 and 577 words. This is a simulation with existing annotations.
No Stanza predictions, weights or Python dependency ship with the library.
Only the lemma is replaced in the simulation. The grammatical features
and parse have separate targets. Exact bundle strings in UD and MACULA
differ in inventory and conventions, so the raw cross-schema feature
agreements in the TSVs do not rank the systems' linguistic quality.

### Leakage checks

We screened normalized whole passages against public UD 2.17 training files.
The files are proxies for possible model exposure. We cannot establish the
exact data used by each pretrained model. The comparison misses partial
quotations, parallel editions, changed sentence boundaries and pretraining
overlap. The original GGUF and native training splits were left unchanged.

| Public training source | Matching development passages | Interpretation |
| --- | ---: | --- |
| [Knesset](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTKnesset/tree/r2.17) | 258 / 268 | The [98.77% peer score](he-iahltknesset_nocharlm.paired.tsv) is unsafe as independent evidence. Exclude this peer from the fallback experiment. |
| [Hebrew IAHLTwiki](https://github.com/UniversalDependencies/UD_Hebrew-IAHLTwiki/tree/r2.17) | 0 / 268 | Keep all passages and use the Wiki peer. |
| [Ancient Greek PROIEL](https://github.com/UniversalDependencies/UD_Ancient_Greek-PROIEL/tree/r2.17) | 258 / 1,408 | Exclude matches before running the peer again. Biblical source overlap remains likely. |

We also retained the earlier unscreened Greek [PROIEL](grc-proiel_nocharlm.paired.tsv)
and [Perseus](grc-perseus_nocharlm.paired.tsv) diagnostics. Keep these out
of model selection. No teacher output entered the native training split.

## Reproduce

Run the [native training steps](../../TRAINING.md) and `scripts/split.sh`.
Use the following commands to screen the peer inputs. Keep the public
source terms with any local copy. No UD data or reference weights are
redistributed here.

```sh
for lang in grc he; do
    if [ "$lang" = grc ]; then
        repo=Ancient_Greek-PROIEL
        name=grc_proiel
    else
        repo=Hebrew-IAHLTwiki
        name=he_iahltwiki
    fi
    curl -fsSL "https://raw.githubusercontent.com/UniversalDependencies/UD_$repo/r2.17/$name-ud-train.conllu" -o "inputs/$lang-peer-train.conllu"
    build/crispnlp-prepare exclude "$lang" conllu "inputs/$lang-dev.conllu" "inputs/$lang-peer-train.conllu" > "inputs/$lang-filtered-dev.conllu"
    build/crispnlp surfaces "$lang" "inputs/$lang-filtered-dev.conllu" > "out/$lang-filtered.surfaces.jsonl"
done
```

The [Stanza reference](https://stanfordnlp.github.io/stanza/data_conversion.html)
used Stanza 1.15.1, resources 1.15.0, PyTorch 2.14.1 CPU, two threads,
`package=None`, `tokenize_pretokenized=True` and processors tokenize, POS
and lemma. Set all three packages to `proiel_nocharlm` for Greek and
`iahltwiki_nocharlm` for Hebrew. Pass groups of 32 arrays of strings
from the exported JSONL. Require one corresponding sentence per array and
identical forms. Emit ten tab-separated CoNLL-U columns for every word with
one-based ID, text, lemma, UPOS and FEATS in columns 1, 2, 3, 4 and 6.
Use underscores for absent fields, a blank line after every sentence and
UTF-8 with LF endings. The digests for the model files are relative to the
Stanza resources directory. Other paths are relative to this repository.

```sh
build/crispnlp audit grc inputs/grc.gguf out/grc.split.morph inputs/grc-filtered-dev.conllu out/grc-proiel_nocharlm-filtered.conllu
build/crispnlp audit he inputs/he.gguf out/he.split.morph inputs/he-filtered-dev.conllu out/he-iahltwiki_nocharlm-filtered.conllu
```

The comparator rejects differences in sentence count, token count or
surface spelling. It includes missing peer tags as misses. The
`needed_above_95` column gives the minimum correct count for a strict
pass, with an underscore for an empty denominator. Agreement alone
cannot certify correctness. Evaluate both against reviewed annotations.
