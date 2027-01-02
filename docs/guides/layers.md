# Fitted layers and corpus-specific analysis

[Project overview](../../README.md) · [Guide index](README.md)

## Use fitted layers from a successful workflow

The [CrispNLP workflow](https://github.com/CrispStrobe/CrispNLP/actions/workflows/crispnlp.yml)
retains `experimental-layers` and `development-metrics` for successful runs.
To use the fitted layers without retraining, download the former for the
same source revision into an empty directory and verify the checksums.
This example uses GitHub CLI from the repository root.

```sh
gh run download RUN_ID -n experimental-layers -D out
(cd out && shasum -a 256 -c SHA256SUMS)
cat out/SOURCE
```

Keep the included credits with the layers. GGUF base models and
CrispFolio dictionaries are separate downloads.

## Refine word readings

Add `--word-model` to predict readings for unfamiliar words and
reconsider features such as case on the expanded sentence. The
printed tokens, chosen expansions and surface annotations stay fixed.

```sh
build/crispnlp analyze he --model inputs/he.gguf --clitic-model wiki/he.clitics \
  --word-model wiki/he.words --format expanded 'הוועדה התכנסה בבית.'
```

For Arabic, [train both files](../../TRAINING.md#word-readings) and add
`--word-model out/local/ar.words` to the Arabic example above.
Use `--word-backoff` to preserve complete dictionary readings.
The C++ options are `Config::word_model` and `Config::word_backoff`.
Set `CRISPNLP_WORDS=0` to keep just the clitic decoder. See the
[paired results](../../validation/words/README.md) for gains and losses.

For Arabic news, the optional [case model](../../TRAINING.md#arabic-case-correction)
adjusts case on words with an existing case value. Train it after
the full word model, then add `--case-model out/local/ar.case` to
`analyze`. In C++ set `Config::case_model`. Set `CRISPNLP_CASE=0`
to disable this pass. It requires the full word model and preserves
predicted numerals. No PADT weights ship in the public archives.

To compare another analyzer, `export-words` gives it the exact
predicted word sequence. `compare-words` scores the two outputs
together or lists disagreements with `--review`. See the [CLI
recipe](../../TRAINING.md#comparing-word-readings) and [Arabic and Hebrew
Stanza results](../../validation/peer/README.md).

## Add grammatical readings

```sh
scripts/fetch.sh training
scripts/train.sh
scripts/fetch.sh folio
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.morph \
  --inflections inputs/grc.folio --entities data/entities.tsv 'Ὁ παῖς γράφει.'
printf '%s\n' 'کتاب‌ها' 'می‌خوانم' | build/crispnlp analyze fa --lines \
  --model inputs/fa.gguf --morph out/fa.morph --format conllu
```

Use a model file matching the language. Without `--model`, the runtime
tokenizes and normalizes. Rules and dictionary lookup still work. Trained
morphology needs POS. Omit `--inflections` for Hebrew. Run `--help` for
diacritizer and Arabic Camel Morph options.

No argument after the options reads a whole document from stdin. With
`--lines`, the CLI keeps one model in memory, reads one document per line
and produces JSON Lines by default. Separate workers need separate analyzers.

## Use corpus-specific POS, lemma and morphology

The [corpus recipe](../../TRAINING.md#corpus-specific-models) builds all three
layers for each source. To use a successful workflow run, select its
matching source revision and download a separate archive. Read the
[attribution and license notes](../../data/CORPORA.md).

```sh
gh run download RUN_ID -n latin-persian-ud-cc-by-sa-4 -D ud
(cd ud && shasum -a 256 -c SHA256SUMS)
stem=ud/fa_perdt
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" --format conllu 'من هر روز کتاب می‌خوانم.'
```

Use `fa_seraji` for Seraji conventions and `la_llct` with language
`la` and `inputs/la.gguf` for Latin charters. Keep all three files from
the same fit. The Persian models lose accuracy when swapped.
The `arabic-unimorph-cc-by-sa-3` archive has `ar_ara` layers for
vocalized noun, adjective and verb paradigms. Keep the general Arabic
GGUF tags for running prose.

In C++, set `Config::pos_model` to the POS file. `doc.upos(i)` returns
the tag used for morphology, noun chunks and CoNLL-U. With the optional
tagger active, JSON includes `readings[i].upos`. The original tags,
dependency heads and entity analysis remain in `doc.native`. Omit
`--pos-model` or set `CRISPNLP_POS=0` to restore the prior behavior.

## Select POS, lemma and features together

For Persian PerDT, use the same archive and GGUF as above.

```sh
stem=ud/fa_perdt
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --joint-model "$stem.joint" --joint-retag --format conllu 'من هر روز کتاب می‌خوانم.'
```

With `--joint-retag`, the decoder replaces a reading only when it changes
POS or lemma. Omit that switch to use the whole chosen reading wherever
the model applies. The [paired audits](../../validation/joint/README.md) favor
the latter for Seraji. For Latin, Greek and Hebrew add `--joint-retag`
and `--joint-model` with `la_llct.joint`, `grc.joint` or `he.joint` to
the matching context setup below. Each file is in its context archive.

In C++, set `Config::joint_model` and optionally `Config::joint_retag`.
Look for `joint-form` or `joint-sequence` in the JSON reading source.
Unknown forms keep the earlier analysis with these files. Native output,
entity spans and dictionary candidates remain available. Omit the model
or set `CRISPNLP_JOINT=0` to restore the previous pipeline. See the
[training recipe](../../TRAINING.md#joint-readings) for custom models.

## Choose between Persian readings

The same Latin and Persian archive includes an experimental selector
for Seraji. It improves complete readings from 93.58% to 93.69% on
Seraji development text. Keep the PerDT example above for PerDT data.

```sh
stem=ud/fa_seraji
build/crispnlp analyze fa --model inputs/fa.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --joint-model "$stem.joint" --selector-model "$stem.sel" \
  --format conllu 'من هر روز کتاب می‌خوانم.'
```

Set `Config::selector_model` with `Config::joint_model` and leave
`joint_retag` false. This selector chooses between the earlier prediction
and the joint decoder's choice. A separate experimental ranker can pick
another dictionary reading (`joint-ranked` in JSON). Set `CRISPNLP_SELECTOR=0` for full joint
replacement or `CRISPNLP_JOINT=0` to disable both. See the [paired
results and available readings](../../validation/selector/README.md) and
[training commands](../../TRAINING.md#choosing-among-readings).

## Predict features from the lemma

The optional [lemma-conditioned model](../../validation/paradigm/README.md)
raises joint accuracy from 88.77% to 90.43% on the Koine Greek
development panel. With `experimental-layers` unpacked into `out`
and the base GGUFs downloaded, run

```sh
scripts/fetch.sh folio
build/crispnlp analyze grc --model inputs/grc.gguf --pos-model out/grc-fit.pos \
  --morph out/grc.split.morph --lemma-model out/grc-fit.lemma \
  --inflections inputs/grc.folio --context-model out/grc.agree.ctx \
  --joint-model out/grc.joint --joint-retag \
  --paradigm-model out/grc.paradigm --paradigm-all 'Ὁ παῖς γράφει.'
```

For modern Hebrew, use the separate `hebrew-wiki-cc-by-sa` archive
unpacked into `wiki`. The default limits updates to unseen spellings.
This helped joint accuracy on both Hebrew panels, with a small decrease
in exact feature accuracy on Knesset.

```sh
build/crispnlp analyze he --model inputs/he.gguf --pos-model wiki/he-all.pos \
  --morph wiki/he.extended.morph --lemma-model wiki/he-all.lemma \
  --context-model wiki/he.ctx --joint-model wiki/he.joint --joint-retag \
  --paradigm-model wiki/he.paradigm 'הוועדה דנה בהצעה.'
```

Omit `--joint-retag` to reproduce the Wiki configuration. In C++ use
`Config::paradigm_model` and optionally `Config::paradigm_all`. The JSON
field `readings[i].feature_source` identifies where the model supplied
features. POS, lemma and their original provenance stay fixed. Set
`CRISPNLP_PARADIGM=0` to disable the layer. See the [training
recipe](../../TRAINING.md#morphology-from-the-predicted-lemma).

## Persian and Arabic morphology

On Persian development text, use `--paradigm-model "$stem.paradigm"`
with the Seraji selector example above. For PerDT, add both
`--paradigm-model "$stem.paradigm"` and `--paradigm-all` to the
PerDT joint example. Both models are in `latin-persian-ud-cc-by-sa-4`.
Keep the earlier Latin layer. The [comparisons](../../validation/inflections/README.md)
show why the preferred setting varies with the source.

For **isolated vocalized Arabic inflections**, the optional feature
model improves complete readings but loses exact feature bundles.
Omit the final model option if exact bundles are the priority.

```sh
gh run download RUN_ID -n arabic-unimorph-cc-by-sa-3 -D unimorph
(cd unimorph && shasum -a 256 -c SHA256SUMS)
stem=unimorph/ar_ara
build/crispnlp analyze ar --model inputs/ar.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --paradigm-model "$stem.paradigm" 'كَتَبُوا'
```

For running Arabic text, see the [news experiment](../../validation/padt/README.md)
and [optional training recipe](../../TRAINING.md#arabic-news).
The news models are excluded from the downloadable archives.

## Refine morphology in context

Use the Latin archive above for this example. The additional layer
selects a complete feature bundle after POS and lemma prediction.

```sh
stem=ud/la_llct
build/crispnlp analyze la --model inputs/la.gguf --pos-model "$stem.pos" \
  --morph "$stem.morph" --lemma-model "$stem.lemma" \
  --context-model "$stem.wide.ctx" --format conllu 'in nomine domini'
```

In C++, set `config.context_model` before constructing the analyzer.
Read `doc.readings[i].feats`. Omit the option or set `CRISPNLP_CONTEXT=0`
to restore the original feature predictions. The
[training examples](../../TRAINING.md#contextual-morphology) cover custom data.
The additional models are experimental. In particular, Greek verb readings
lost accuracy even though the overall joint score improved.

| Archive | Optional file | Use with |
| --- | --- | --- |
| `latin-persian-ud-cc-by-sa-4` | `la_llct.wide.ctx` | Latin LLCT layers |
| `experimental-layers` | `grc.agree.ctx` | Greek split morphology, fitted POS and lemma, CrispFolio |
| `hebrew-wiki-cc-by-sa` | `he.ctx` | Expanded Hebrew morphology, POS and lemma |

For Persian, keep the split model. The same context experiments yielded
mixed results. For Arabic, only the local QuranMorph study had sentence
context. See the [paired results](../../validation/context/README.md).

## Use the experimental Greek and Hebrew models

The [split trainer](../../TRAINING.md#split-lemma-and-bundle-training) separates
the lemma decision from grammatical feature prediction. Use the
`*.split.morph` files from the hosted archive or run `scripts/split.sh`
after training above. Both versions use the same API.

```sh
build/crispnlp analyze he --model inputs/he.gguf --morph out/he.split.morph 'הוועדה דנה בהצעה.'
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.split.morph 'Ὁ παῖς γράφει.'
```

## Improve unfamiliar Greek and Hebrew forms

The optional C++ [lemma ranker](../../TRAINING.md#native-lemma-fallback)
uses the same five-language pipeline. The measured models cover Greek
and modern Hebrew. After downloading `experimental-layers` into `out`
and running `scripts/fetch.sh folio`, use the Greek model as follows.

```sh
build/crispnlp analyze grc --model inputs/grc.gguf --morph out/grc.split.morph \
  --lemma-model out/grc-fit.lemma --inflections inputs/grc.folio 'Ὁ παῖς γράφει.'
```

For Hebrew, use `out/he-plus.lemma` with `out/he.split.morph` for the
parliamentary training data alone. To include Wiki training data,
download the second archive from the same run and keep the
[included terms](../../data/HEBREW-WIKI.md) with the model files.

```sh
gh run download RUN_ID -n hebrew-wiki-cc-by-sa -D wiki
(cd wiki && shasum -a 256 -c SHA256SUMS)
cmp out/SOURCE wiki/SOURCE
build/crispnlp analyze he --model inputs/he.gguf --morph wiki/he.extended.morph \
  --lemma-model wiki/he-all.lemma 'הוועדה דנה בהצעה.'
```

In C++, set `config.lemma_model` before constructing the analyzer. The
new sources are `lemma-lexicon`, `lemma-inflection`, `lemma-edit` and
`lemma-copy`. Omit the option or set `CRISPNLP_LEMMA=0` for the previous
behavior. The base GGUF and browser demo are unchanged.

## Recognize names in context

After downloading the training inputs above, fit the optional entity
models for Arabic, Hebrew and Persian. The [entity recipe](../../TRAINING.md#contextual-named-entities)
also accepts your own labelled passages in any of the five languages.

```sh
scripts/fetch.sh ner
scripts/ner.sh
build/crispnlp analyze ar --model inputs/ar.gguf --entity-model out/ar.ner 'زار ابن سينا بغداد.'
```

The C++ equivalent is `config.entity_model = "out/ar.ner"` before creating
the analyzer. With this option the sequence model supplies the entity
spans. Phrase rules still override overlaps. Omit the option to use the
original GGUF predictions. The original spans always remain available in
`native.entities`.
