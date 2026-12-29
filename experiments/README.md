# Sentence models and CrispFolio candidates

The [results](../validation/sentence/README.md) separate corpus coverage, native dictionary changes, trainability and decoded accuracy. These experiments do not change the default models. Keep annotated data, generated dictionaries, predictions and neural checkpoints in private scratch storage. The reports include the small Arabic logistic fit for reproducibility. Follow [training credits and restrictions](../TRAINING.md) for each treebank and teacher. The application uses C++17. Reference fitting and the data checks use Python 3.11 or later with PyTorch, requests, gguf and onnx.

## Inputs and native dictionary comparison

Run from the root of a clean CrispNLP checkout with the CLI and prepare tool built. The [coverage adapter](folio.py) verifies the two lexical payloads against digests, uses pinned independent works for the vocabulary checks and produces counts only. The Greek lookup keeps the printed Dodson label. The Arabic lookup retains every matching generated principal form. A form does not establish a sense, POS in context or the right word ending.

```sh
mkdir -p out/sentence
for task in training corpora padt ner models folio
do
    scripts/fetch.sh "$task"
done
python experiments/folio.py out/sentence/cov.json
python experiments/supplement.py out/sentence/supplement.json
bash experiments/readings.sh out/sentence
python experiments/test_fallback.py build/crispnlp
```

The two local `*.extra.folio` files are minimal experimental indexes for CrispNLP. Keep them out of source distributions. For Arabic, retain [ChainBank and Camel Morph credits, notices and licence](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3). The adaptation groups generated forms by lemma, removes sense ordinals and retains alternative lemmas. Dodson, Sandborg-Petersen and Biblical Humanities supplied the [CC0 Greek XML](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/b7d73c0eb3aa74f38e58e0106227c2fc009a7053/learning/tier-a/dodson-greek-lexicon).

```sh
build/crispnlp analyze grc --model inputs/grc.gguf \
    --morph inputs/grc.morph --lemma-model inputs/grc.lemma \
    --inflections inputs/grc.folio --fallback-inflections inputs/grc.extra.folio \
    'ἐν ἀρχῇ ἦν ὁ λόγος'
```

In C++ set `Config::inflections` and `Config::fallback_inflections`. The analyzer tries all normal primary lookup paths before consulting the fallback. It preserves ambiguous primary entries. Existing native readings and the supervised dictionary still take precedence. Omit the second option to restore the single-pack behavior.

## Five-language word experiment

```sh
python experiments/test_sentence.py
bash experiments/words.sh out/sentence/smoke --epochs 1 --width 32 --layers 1 --limit 512
bash experiments/words.sh out/sentence/fit --epochs 12 --width 160 --layers 3
```

Each language learns separate parameters. Input channels hash the spelling, affixes, title case, Persian joiner presence and length. The shared design combines bidirectional GRUs, masked self-attention and four gated projections. Each fit removes normalized word sequences in development, masks absent tasks and fits label inventories on training alone. Unseen development labels count as errors. The model has heads for UPOS, lemma edits, whole feature bundles, membership in a multiword token, dependency arcs and relations, and optional aligned Hebrew BIOSE labels. A dependency head can select root, but cannot select itself or padding.

These are isolated training diagnostics with supplied words. A suffix edit copies a prefix and replaces the remainder. The joint measure uses the canonical edit class, POS and features on labeled nonpunctuation words. A component prediction does not recover the clitic split. The independent arc decisions may contain cycles. The Hebrew entity measure scores labels per word. Use the separate native check below for tree decoding and Hebrew entity spans. Raw tokenization and calibration still need separate tests. Greek MACULA supplies morphology and no dependency supervision in this projection.

### Native word decoding

Use the independent runtime checkout from the next section. Install the ICU and zlib development libraries for Unicode preprocessing and stable feature buckets. From the project root run

```sh
runtime=$PWD/out/sentence/runtime
cmake -S experiments -B out/sentence/native -DCRISPNLP_WORD_REFERENCE=ON \
    -DCRISPNLP_EMBED_SOURCE="$runtime" -DCMAKE_BUILD_TYPE=Release
cmake --build out/sentence/native --target crispnlp-marks crispnlp-sentence crispnlp-restore
python experiments/test_native.py "$runtime" out/sentence/native
bash experiments/native_words.sh out/sentence/fit out/sentence/native/crispnlp-sentence
echo 'ذهب محمد إلى السوق' | out/sentence/native/crispnlp-sentence out/sentence/fit/ar/words.gguf
```

The example assumes supplied word boundaries. Use a single space between words, or tabs if a form contains spaces. Input sentences have at most 512 words. The reader predicts UPOS, suffix edits, feature bundles, component membership and any supervised entity labels. It selects a root from the relation scores and uses CrispEmbed's maximum spanning tree implementation for non-root attachments. MACULA syntax columns remain empty. For a graph with one word the root is the only arc.

The exporter tests individual decisions on the first ten development sentences before tree decoding. It separately checks every decoded tree for one root, root labels and acyclicity. The native joint count compares the resulting lemma, UPOS and features on eligible words. Arc counts include punctuation. The Hebrew span counts require a complete BIOSE sequence of the same type at the same supplied word offsets. A mismatch in a probe is recorded even if the total accuracy is unchanged.

### Training dictionary

The export step also saves the raw C++ predictions in each private fit directory. The following comparison keeps the predicted POS and requires a single observed lemma across at least two training examples of the exact printed form and POS. The dictionary builder applies the same development exclusion as the complete fit. It never uses the reference POS at inference.

```sh
bash experiments/restore.sh out/sentence/fit out/sentence/native/crispnlp-restore
echo 'ذهب محمد إلى السوق' | out/sentence/native/crispnlp-sentence out/sentence/fit/ar/words.gguf | \
    out/sentence/native/crispnlp-restore ar out/sentence/fit/ar/lemmas.tsv
```

The filter accepts the ten columns emitted by the sentence decoder. It leaves every field except the lemma unchanged. Keep these dictionaries with the corresponding local checkpoints under the original data terms.

## Arabic vocalization and C++ reference

Use an independent runtime checkout so the probe can reproduce the original pilot panel. The paths in this block are relative to the project root.

```sh
mkdir -p out/sentence
(cd out/sentence && bash ../../experiments/runtime.sh)
runtime=$PWD/out/sentence/runtime
cmake -S "$runtime/tools/diacritics" -B out/sentence/diacritics
cmake --build out/sentence/diacritics --target crispembed-diacritizer
cmake -S experiments -B out/sentence/reference -DCRISPNLP_EMBED_SOURCE="$runtime" -DCMAKE_BUILD_TYPE=Release
cmake --build out/sentence/reference --target crispnlp-marks
cd out/sentence
python ../../experiments/paired_arabic.py runtime diacritics/libcrispembed-diacritizer.so paired.json
python ../../experiments/train_marks.py runtime marks --width 224 --epochs 24
python ../../experiments/parity.py runtime marks ./reference/crispnlp-marks --quantize
echo 'إنما الأعمال بالنيات' | ./reference/crispnlp-marks marks/marks.gguf
```

The Linux command names the shared library explicitly. The source pin includes the [pilot training manifest](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/tools/diacritics/train/arabic_sources.json) and [later reader credits](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/tools/diacritics/train/devotional_sources.json). Both panels use the same split checks and exclusions as the pilot. The training input is Arabic letters with single spaces in report order. Each window holds up to 176 characters and breaks before a word. This protocol omits punctuation. The optional dictionary input doubles the letter ID range for whole words found in the generated inventory, without supplying vowel labels. Two heads predict word-final and internal marks. Compare runs with and without `--lexicon` at fixed width and epoch count and use `--attention 0` for the recurrent control. Development whole-word matches select one epoch before scoring the frozen reports.

The standalone `crispnlp-marks` executable consumes normalized unpointed Arabic reports, one per line. It rejects unsupported characters. The experimental GGUF architecture has separate weights and differs from the published CrispEmbed diacritizer format. F16 and Q8 tensors expand once to F32 for computation. The compression test counts all changed words, including unscored context, and scores the same eligible words for each precision. Do not infer inference speed or memory reductions from file size.

### Reader-specific Arabic comparison

Continue in `out/sentence` with the same Linux build. The selector uses the two published Q8 models. It needs no new neural checkpoint.

```sh
lib=diacritics/libcrispembed-diacritizer.so
python ../../experiments/confidence.py runtime "$lib" confidence.json
python ../../experiments/confidence.py runtime "$lib" reserve.json confidence.json
g++ -std=c++17 -O3 -Wall -Wextra -Iruntime/src ../../experiments/combine.cpp \
    -Ldiacritics -lcrispembed-diacritizer -Wl,-rpath,"$PWD/diacritics" -o crispnlp-combine
python ../../experiments/native_confidence.py runtime confidence.json ./crispnlp-combine reserve.json
printf 'al-kulayni/al-kafi-vol-2-book-2/thaqalayn/ar-vocalized\tإنما الأعمال بالنيات\n' | \
    ./crispnlp-combine ichkil.gguf pilot.gguf selector.txt --by-reader
```

The first invocation fits a regularized logistic model on disagreements in the original pilot development split. The inputs include each model's confidence, word-final position, shadda and bare-letter flags, disagreement rate and mark counts from training. The second invocation verifies the fit, reuses the saved coefficients and scores the complementary reports. The native check builds a private count index and compares scores for each reader. Credit the [original training sources](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/tools/diacritics/train/arabic_sources.json) and retain their terms when working with derived data.

With `--by-reader` provide the full CrispFolio reader ID, a tab and normalized unpointed text. Only the three al-Kāfī volume 2 editions listed in the [comparison](../validation/sentence/reserve.json) use both engines. Other IDs use Ichkil. Without the flag every input line is plain text and runs both engines. This is a research executable. The regular CrispNLP analyzer does not require either model.
