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

## Standalone Arabic restoration

This path runs one CrispTashkeel network. It takes no Ichkil weights, scores or teacher labels. The optional C++ context model learns counts from screened Arabic training passages. A pair of small conditional classifiers uses the native network scores, whole-word counts, a domain-specific count table and contexts containing the previous word, next word or both. Contexts other than unigrams require two observations. Each letter has 15 possible outputs, including no mark. Word endings have their own fitted coefficients.

From the project root on Linux with the Python dependencies above, run the following. Use an empty working directory for a new runtime checkout. The training scripts keep corpus-derived artifacts in the working directory.

```sh
mkdir -p out/independent
cd out/independent
bash ../../experiments/runtime.sh
bash ../../experiments/standalone.sh
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel standalone/pilot.gguf \
    standalone/readings.txt standalone/weights.txt
```

With an existing bundle, use `bash ../../experiments/standalone.sh --build-only` after the runtime checkout. Extract your matching model and index files into `standalone/`. The standalone executable requires the linked CrispEmbed diacritizer library. The full training and export steps require Python. Inference uses only C++.

The two output columns contain the network reading and the corrected reading. Use normalized, unpointed text with a single space between words. The adapter uses the pinned pilot alphabet, 128-position windows and 64-position overlap. The score API requires a compatible Arabic model and label order. Keep the dictionary and coefficients paired with their model.

To add the native pattern classifier, use the following commands. It trains on unpointed text paired with the supplied marks. Three passes over all retained passages precede two passes over the pilot and related sources. It hashes letter sequences into a fixed table and quantizes each class weight to a signed byte. The fourth argument loads this table and requires the corresponding 24 coefficients for each head. The example selects the corrected column.

```sh
bash ../../experiments/standalone.sh --patterns
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel standalone/pilot.gguf \
    standalone/readings.txt standalone/patterns-weights.txt standalone/patterns.bin | cut -f2
python ../../experiments/test_standalone_model.py runtime ./crispnlp-tashkeel
```

### Additional training text and C++ network

The optional `--spans` screen removes every matching eight-word span from related reports and keeps each remaining stretch separately if it has at least eight words and passes the overlap, duplicate and density checks again. It writes into `standalone-spans/`. The default remains whole-report exclusion. Use `--spans --patterns` to test the screening change in isolation.

The `--network` option includes the pattern classifier and trains a small neural network in C++ on CPU. It sums 64-dimensional embeddings for spelling, position, surrounding characters and adjacent words. It clips hidden units to [0, 2] and uses a 15-class output layer. Four shuffled passes over the full mix precede three passes over pilot and related material. The decoder reloads signed-byte embeddings and adds three inputs per candidate to the calibration. Use the resulting 27 coefficients per head with the exact same network, pattern table and context index.

```sh
bash ../../experiments/standalone.sh --spans --network
d=standalone-spans
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel "$d/pilot.gguf" "$d/readings.txt" \
    "$d/patterns-network-weights.txt" "$d/patterns.bin" "$d/network.bin" | cut -f2
```

With a trained network bundle in the working directory, the following commands run the corrected output directly. Start after `runtime.sh` in a clean working directory. All components must come from the same training run.

```sh
bash ../../experiments/standalone.sh --build-only
mkdir -p standalone-spans
tar -xzf crisp-tashkeel-network.tar.gz -C standalone-spans
d=standalone-spans
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel "$d/pilot.gguf" "$d/readings.txt" \
    "$d/patterns-network-weights.txt" "$d/patterns.bin" "$d/network.bin" | cut -f2
```

### Word context in the native decoder

Run the following after `standalone.sh --spans --network`. This recipe uses the same screened text, the original Q8 pilot and the two earlier classifiers. The audit counts complete training readings for errors in the earlier combination. The word encoder trains from random weights on CPU using PyTorch. It needs no teacher labels. A second phase adapts the best checkpoint to the pilot and related books. The first checkpoint with the most development words correct across all modeled positions wins.

```sh
d=standalone-spans
python ../../experiments/audit_arabic.py runtime "$d" "$d" ./crispnlp-tashkeel
python ../../experiments/train_word_context.py "$d"
python ../../experiments/evaluate_word_context.py runtime "$d" "$d" ./crispnlp-tashkeel
```

The encoder sums ten hashed embeddings for the complete word, its prefix and suffix of lengths one through four, and its length. Three residual convolutions with dilations 1, 2 and 1 see up to four words on each side inside consecutive blocks of 48 words. One head predicts marks on the first eight internal letters and a separate slot predicts the final letter. On longer words the other classifiers supply scores at the intervening positions. No neighboring reference marks enter inference. The calibration learns separate weights for internal and final letters on 86 development reports.

The evaluator checks the encoder digest and compares C++ scores with PyTorch on ten development blocks before calibration. It requires the earlier decoder to reproduce each saved book result. Keep `probe.npy` and the training checkpoint out of the inference package. To run an existing matching bundle after building the CLI and its linked library, use the following commands.

```sh
mkdir -p words
tar -xzf crisp-tashkeel-words.tar.gz -C words
d=words
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel "$d/pilot.gguf" "$d/readings.txt" \
    "$d/words-weights.txt" "$d/patterns.bin" "$d/network.bin" "$d/words.bin" | cut -f2
```

The optional `--explicit-la` flag goes immediately after the executable. It writes fatḥa on lām before plain alif when the pair has only an optional fatḥa or a shadda on lām and an optional fatḥa on alif. It preserves shadda and leaves other vowels alone. Use it for editions that explicitly mark this long vowel. The first column always contains the unchanged pilot prediction. See the [separate comparisons](../validation/sentence/standalone/README.md#word-context-and-orthography) before choosing a spelling convention.

### Complete readings

After the word context recipe, run the following command to train and evaluate a second pass. Its Python trainer holds several million counters in memory. Use a hosted CPU machine with ample RAM. The executable loads the exported lookup table and runs both passes in C++.

```sh
d=standalone-spans
python ../../experiments/rank_readings.py runtime "$d" "$d" ./crispnlp-tashkeel --words
```

The candidates are the first prediction and all complete readings observed for an ambiguous spelling with at least ten marked examples. Training counts use the two words on either side, their endings and nearby letter and vowel patterns. The second pass uses only the first pass predictions for these contexts at inference. The calibration fits examples with multiple candidates and a reachable development reference. Evaluation includes all eligible words regardless of reachability. Export folds the calibrated count contributions into the index and drops contexts seen only once. The evaluator checks every scored C++ reading against the uncompressed reference computation.

For an existing ranked bundle, use the same build instructions and the following invocation. The index must match the first pass it was fitted with. To request explicit fatḥa on lām before alif, put `--explicit-la` before `--rank`.

```sh
mkdir -p ranked
tar -xzf crisp-tashkeel-ranked.tar.gz -C ranked
d=ranked
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh "$d"

# Equivalent direct call
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --rank "$d/rank.txt" \
    "$d/pilot.gguf" "$d/readings.txt" "$d/words-weights.txt" \
    "$d/patterns.bin" "$d/network.bin" "$d/words.bin" | cut -f2
```

The shell launcher uses the compact pair when `reviser.gguf` is present. Otherwise it selects the most complete set of files present, applies the ranker if `rank.txt` exists and prints the second column. Extract each bundle to its own clean directory. The launcher assumes a matching set of files and does not check their provenance. It expects `./crispnlp-tashkeel` unless `CRISPNLP_TASHKEEL` gives the path to the executable. It accepts `--explicit-la` before the directory argument.

### Replacing the recurrent base

For a new neural fit use the following command in the same working directory. It trains from random initialization on the screened mix, then adapts the best development checkpoint to the smaller pilot and related sources. It selects by exact development words across both stages. The exported Q8 network uses CrispEmbed's native LSTM architecture. The context parameters are refitted for that checkpoint. The Q8 network also runs without the context tables.

```sh
bash ../../experiments/standalone.sh --retrained
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel standalone/standalone-q8_0.gguf \
    standalone/readings.txt standalone/neural-weights.txt
```

### Compact Arabic model

For the strongest measured result on the two larger Arabic panels, use the original Q8 pilot plus the new Q8 reviser. They run together in C++ without count tables, Python, an external teacher or a network connection. Inference still requires the linked CrispEmbed diacritizer library. In the native build directory after `runtime.sh`, run the following.

```sh
bash ../../experiments/standalone.sh --build-only
mkdir -p compact
tar -xzf crisp-tashkeel-compact.tar.gz -C compact
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --compact compact/pilot.gguf compact/reviser.gguf

# Same invocation through the launcher
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh compact
```

The two arguments have different roles. The [published pilot](https://huggingface.co/cstr/CrispTashkeel-GGUF/tree/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77) controls which letters stay bare. The fresh model can revise each nonempty label only if it also predicts a mark. Both receive normalized unpointed Arabic reports. The command emits one restored line per input. `--explicit-la` goes before `--compact` when requested by the edition. See the [paired results and limitations](../validation/sentence/standalone/README.md#compact-two-pass-model).

To build the pair from your own run, follow [the recurrent training recipe](#comparing-recurrent-models) and use the fresh model from the first stage. Copy the original pilot downloaded by the second stage, not the fine-tuned pilot.

```sh
mkdir -p compact
cp standalone-spans/pilot.gguf standalone-spans/neural.json standalone-spans/sources.json compact/
cp standalone-spans/standalone-q8_0.gguf compact/reviser.gguf
python ../../experiments/test_compact.py runtime standalone-spans compact ./crispnlp-tashkeel
```

### Vowel spelling and score comparisons

Use `--vowel-spelling` only for editions with unmarked long ī and ū and fatḥatan on final alif. The flag removes sukūn on yāʾ after kasra and wāw after ḍamma, including after shadda with the corresponding vowel. If the reviser votes for fatḥatan on an otherwise bare final alif, the flag accepts it when the preceding letter is bare or has only shadda. Existing vowel marks on the preceding letter prevent duplication. This convention is independent of `--explicit-la`. When using both flags, put `--explicit-la` first.

```sh
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --compact compact/pilot.gguf compact/reviser.gguf
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh --vowel-spelling compact
```

The following comparisons expect the compact bundle and a checkout of the pinned runtime. The first two commands use the screened reports created by `standalone_data.py runtime standalone-spans --spans`. The last checks both original test volumes independently and aborts if the pilot’s published counts change. It uses two CPU workers for the two models.

```sh
python ../../experiments/compare_mark_scores.py standalone-spans compact ./crispnlp-tashkeel
python ../../experiments/test_vowel_spelling.py runtime standalone-spans compact ./crispnlp-tashkeel
python ../../experiments/test_uyun.py runtime compact ./crispnlp-tashkeel uyun.json
```

The score probe returns the fifteen raw scores for each letter in order, omitting spaces. The score comparison combines nonempty label scores with each pilot weight in 0.25, 0.5, 1 and 2, keeping the reviser weight at 1. The `shared` variants preserve the original pilot label when the reviser proposes leaving the position bare. The `nonzero` column takes the reviser's best nonempty prediction wherever the pilot supplies a mark. The [evaluation](../validation/sentence/standalone/README.md#vowel-choice-and-spelling) keeps all of these comparisons separate from deployed behavior.

### Learned placement

The optional classifier can remove a mark or supply the reviser's best nonempty prediction where the pilot left a letter bare. It preserves the compact pair's choice wherever the original mark survives. The independent spelling rules run last. The runtime reads two small ensembles of decision trees in C++17. It needs no Python package or dictionary.

Rebuild the standalone executable with the pinned runtime and use the same compact models and screened data as above. Install LightGBM for training. Run on a little-endian CPU host. The private score cache stores native float32 scores, input hashes and model hashes. Keep it separate from the inference bundle.

```sh
python ../../experiments/cache_placement.py runtime standalone-spans compact ./crispnlp-tashkeel placement-scores.npz
g++ -std=c++17 -O2 ../../experiments/test_placement.cpp -o test-placement
python ../../experiments/train_placement.py runtime standalone-spans compact placement-scores.npz ./crispnlp-tashkeel
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --placement compact/placement.txt --compact compact/pilot.gguf compact/reviser.gguf
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh --vowel-spelling --placement compact
```

The trainer writes `placement.txt` and `placement.json` into the compact directory. The first ensemble uses five letters, distances to word boundaries and adjacent marks from the screened training words. At prediction time it reads adjacent predictions from a frozen copy of the compact output. The second ensemble combines that score with the same context and both models' margins and top nonempty labels. It trains on development reports only. Each of five folds withholds every fifth report from this second fit. The decision threshold maximizes pooled exact words for the held-out folds after spelling. The classifier is then refitted on all 86 development reports before reading evaluation scores. The [evaluation](../validation/sentence/standalone/README.md#learned-placement) includes successes and regressions.

### Fitting an edition profile

A small sample of a pointed edition can tell the decoder how the editor places vowels. Use a bundle with `pilot.gguf`, `reviser.gguf` and `placement.txt` as described above. Both fitting and application run in C++17. Neither command needs Python or a GPU.

Prepare a UTF-8 sample with one report per line, spaces between words and the same normalized Arabic letters as the bare input. Keep the known marks on each word. Omit **all** marks from words with missing or uncertain annotations. Bare words supply context and contribute no votes. A partially marked word is treated as a complete example including its bare positions. Use the supported short vowels, tanwīn, sukūn and shadda combinations. The fitter accepts shadda on either side of the vowel. Strip punctuation, digits, Qurʾānic signs and other unsupported characters first.

```sh
../../experiments/restore_arabic.sh fit-edition compact < sample.txt > book.profile
../../experiments/restore_arabic.sh --edition book.profile compact < bare.txt > pointed.txt
```

The equivalent native commands are

```sh
./crispnlp-tashkeel fit-edition compact/placement.txt compact/pilot.gguf compact/reviser.gguf < sample.txt > book.profile
./crispnlp-tashkeel --edition book.profile compact/placement.txt compact/pilot.gguf compact/reviser.gguf < bare.txt > pointed.txt
```

The fitter compares complete words with and without learned placement, using vowel spelling in both cases. A tie keeps compact spelling. It counts every prediction, including unchanged words. A replacement for a whole predicted reading or its internal marks needs at least two votes and 80% agreement. A replacement for a predicted mark in a three-letter window needs four votes and 90% agreement. Whole-word edits take priority. Internal edits leave the ending available for a local correction. Each rule reads the original predictions so one edit cannot trigger another.

Keep the profile with the weights used in fitting. It can contain individual source words and should follow the sample's distribution terms. Profiles are optional. The ordinary compact and placement commands continue to work without a sample.

To reproduce the [edition comparison](../validation/sentence/standalone/README.md#edition-calibration), use the replay executable and private score cache from learned placement. Include `placement.json` and `compact-check.json` with the fitted models. The evaluator writes one profile per edition to the working directory.

```sh
python ../../experiments/test_edition.py runtime compact placement-scores.npz edition.json
```

Run the sample-size comparison after the preceding command, keeping the same directory and cache. It fits the first one, three and five disjoint reports of each edition and verifies that using the complete sample regenerates the first profile byte for byte. It also tests recoverable passages from the excluded reports. The timing command needs Linux and the earlier ranked model directory. It measures the native executable with process startup and model loading included.

```sh
python ../../experiments/test_edition_scale.py runtime compact placement-scores.npz edition-scale.json
python ../../experiments/bench_compact.py runtime compact ranked ./crispnlp-tashkeel compact-speed.json
```

For a sample where a single report might dominate the decoder choice, use `fit-stable` in place of `fit-edition`. This asks whether learned placement would still win after removing any single report. If any removal gives a tie or a loss, the fitter keeps compact spelling and still learns recurring corrections from the entire sample. A single report always retains compact spelling in this mode. Keep report boundaries intact. Both fitters write the same profile format and use the same `--edition` command for decoding.

```sh
../../experiments/restore_arabic.sh fit-stable compact < sample.txt > book.profile
g++ -std=c++17 -O2 ../../experiments/test_stability.cpp -o test-stability
python ../../experiments/test_stability.py runtime compact placement-scores.npz stability.json
```

The [subset comparison](../validation/sentence/standalone/README.md#sensitivity-to-calibration-reports) checks each one-, three- and five-report combination plus the full sample. It uses the same native placement replay executable as the calibration study.

### Rescoring vowels without an edition sample

Use the original compact pair and a fitted vowel scorer. The decoder applies compact vowel spelling first. It keeps the same bare positions and chooses among the 14 nonempty labels at each marked position. The optional scorer needs no sample of the target text. It uses no placement profile.

```sh
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh --rescore compact
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --rescore compact/vowels.txt compact/evidence.txt compact/pilot.gguf compact/reviser.gguf
```

To fit the scorer, use the same screened training set, original compact pair, native score cache and count table as in the placement and ranked experiments. The compact directory must contain `sources.json` and `compact-check.json`. The table can also be regenerated directly with `./crispnlp-tashkeel train standalone-spans/fit.txt > readings.txt`.

```sh
cmp standalone-spans/sources.json ranked/sources.json
python ../../experiments/train_rescore.py runtime standalone-spans compact placement-scores.npz ranked/readings.txt
```

The [comparison](../validation/sentence/standalone/README.md#rescoring-vowel-choices) also tests the best development variant with internal marks frozen. Use the same native command with `compact/endings.txt` in place of `compact/vowels.txt`. A scorer with zero lexical coefficients skips loading the evidence table.

The trainer writes `vowels.txt`, `endings.txt`, `evidence.txt` and `rescore.json` under `compact`. It retains entries with at least eight observed words in the word tables and sixteen examples in the neighboring-word tables. The counts include bare observations for the support cutoff. The relative frequencies used for choosing a vowel condition on marked positions. Keep the table under the source terms described below.

### Weighted vowel training

The separate reviser experiment starts from the original compact pair. It scales cross entropy on bare positions by 0.1 and weights word endings by 1.5. It trains on all screened data for three epochs, reloads the best checkpoint including the initial model, then trains on the pilot and related books for four epochs. Selection uses the complete two-pass word prediction in padded development windows. The native comparison measures the exported Q8 model with the spelling option and overlapping inference windows.

```sh
python ../../experiments/train_vowel_choice.py runtime standalone-spans compact/reviser.gguf compact/neural.json
python ../../experiments/test_vowel_choice.py runtime standalone-spans compact/reviser.gguf ./crispnlp-tashkeel
```

This writes `choice.gguf`, `choice.json` and `choice-native.json` into the screened data directory. Keep the original compact weights for the separately fitted placement model.

### Recurrent model with attention

This experiment uses the original compact pair and the same screened training set. Start in the native build directory with `runtime`, `standalone-spans` and `compact` prepared as above. The trainer checks the recurrent source digest against `neural.json` and downloads the pinned pilot. Use a CUDA host for training. Inference uses the existing C++ executable.

```sh
cmp compact/sources.json standalone-spans/sources.json
python ../../experiments/train_attention.py runtime standalone-spans compact/reviser.gguf compact/neural.json
python ../../experiments/test_attention.py runtime standalone-spans compact/reviser.gguf diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --compact compact/pilot.gguf standalone-spans/attention-q8_0.gguf
```

The two bidirectional LSTMs and the output projection stay frozen. Each new block has four attention heads, two layer normalizations, a GELU feed-forward layer with twice the state width and learned residual scales. Zero scales preserve the initial prediction. Only the attention blocks are saved in `attention.pt`. The two GGUF exports include the entire network and can run without the checkpoint. The training cache contains half-precision hidden states. Padding is excluded from attention keys during fitting. Model selection uses unpadded windows with the same midpoint rule as native decoding.

The [evaluation](../validation/sentence/standalone/README.md#recurrent-model-with-attention) separates the unpadded development results from the padded export comparison. Keep the original compact directory intact for any profile, placement or calibration model fitted to those original weights.
For the separate single-file comparison, start in a fresh directory called `single` with the same screened text files. The `--single` mode uses just the pilot and related training rows. Every training letter receives the same overlapping context window it would receive from the decoder. Short reports pass through the recurrent encoder without padding. Each eligible position contributes to the loss once. The original model is recorded as a control. The best **trained** epoch by direct single-model development accuracy is exported even if it loses to the control, so the benchmark can measure an active attention model.

```sh
mkdir -p single
for part in fit dev initial fresh reserve; do cp "standalone-spans/$part.txt" single/; done
python ../../experiments/train_attention.py runtime single compact/reviser.gguf compact/neural.json --single
python ../../experiments/test_attention.py runtime single compact/reviser.gguf diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --base single/attention-q8_0.gguf
```

Repeat the single-file commands with a separate data directory and `--single-padded` to fit on the original word-aligned, padded training windows. This changes how the recurrent states are prepared. Both variants still select checkpoints on unpadded development windows and use the same direct decoder for evaluation.

The `--base` command needs only the new GGUF and the C++ runtime. The single-file benchmark compares it with `--base compact/reviser.gguf`. Each experiment writes `attention.json` and `attention-native.json` under its own data directory.

To test both trained candidates as the second pass of the compact decoder, collect their Q8 files with the matching training summaries. The comparison verifies all three network digests for each candidate and checks the combined CLI against sequential decoding on the additional panel.

```sh
mkdir -p candidates
for name in single padded; do
    cp "$name/attention.json" "candidates/$name.json"
    cp "$name/attention-q8_0.gguf" "candidates/$name-q8_0.gguf"
done
python ../../experiments/test_attention_pair.py runtime standalone-spans compact candidates ./crispnlp-tashkeel attention-pair.json
```

### Joint training and mark placement

Use the same pinned runtime, screened text files and compact directory as in the [frozen encoder experiment](#recurrent-model-with-attention). The joint runs train the imported embedding, recurrent layers and projections along with both attention blocks. Training uses full precision, five epochs, a starting learning rate of 0.00015 on imported parameters and 0.0005 on the new blocks. Each update combines up to 192 windows, grouped by length so that the backward LSTM never reads padding. Development evaluation recomputes recurrent states after every epoch. The checkpoint now contains the complete model. The same C++ executable reads the resulting GGUF.

Both modes select the best trained epoch by direct single-file exact words on the original development labels. The `--joint` mode uses the original training labels. In `--joint-placement` the pilot decides whether a letter bears a mark. When both pilot and reference supply a mark, the reference determines which one. If only the pilot supplies one, its mark is used. Spaces, padding, positions owned by adjacent windows and unscored words stay outside the loss. Neither mode learns from the reader panels.

```sh
cmp compact/sources.json standalone-spans/sources.json
mkdir -p candidates
for name in joint placement; do
    mkdir -p "$name"
    for part in fit dev initial fresh reserve; do cp "standalone-spans/$part.txt" "$name/"; done
    mode=--joint
    if [ "$name" = placement ]; then mode=--joint-placement; fi
    python ../../experiments/train_attention.py runtime "$name" compact/reviser.gguf compact/neural.json "$mode"
    python ../../experiments/test_attention.py runtime "$name" compact/reviser.gguf diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel
    cp "$name/attention.json" "candidates/$name.json"
    cp "$name/attention-q8_0.gguf" "candidates/$name-q8_0.gguf"
    python ../../experiments/test_attention_pair.py runtime standalone-spans compact candidates ./crispnlp-tashkeel "$name-pair.json" "$name"
done
```

A smaller control fits only the original reviser's bare-letter output row and bias. The target is the pilot's binary decision on each eligible training letter. The fit minimizes binary cross entropy on the difference between the bare logit and the strongest vowel logit, with a quadratic penalty on moving the row from its starting value. There is no development tuning. The exporter checks every tensor against the original and the native test checks that all nonempty label scores stay identical.

```sh
python ../../experiments/train_bare_row.py runtime standalone-spans compact diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel candidates
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --base candidates/bare-q8_0.gguf
```

Use the [single-file comparison](../validation/sentence/standalone/README.md#joint-training-and-mark-placement) to measure the existing spelling option on both the original and pilot-guided Q8 models. It verifies the native spelling changes letter by letter, then compares the two models with the same option enabled.

```sh
python ../../experiments/test_single_spelling.py runtime standalone-spans compact/reviser.gguf candidates ./crispnlp-tashkeel single-spelling.json
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --base candidates/placement-q8_0.gguf
```

### Mixing placement supervision inside words

Start with the same screened files, compact reviser and pilot-guided Q8 export as in [joint training](#joint-training-and-mark-placement). Use an empty directory for each run. The first two runs restore the original label on every scored word ending, including bare endings. Inside words the `internal` run keeps the pilot's placement policy. The `mixed` run combines cross entropy on those targets with cross entropy on the original labels in a 3 to 1 ratio. A third run, `mixed-pilot`, uses the same internal mixture but keeps the pilot-guided targets at endings. All retain the 1.5 weight on endings. The masking rules, training seed, batch order, five epochs and development selection rule are unchanged.

```sh
cmp compact/sources.json standalone-spans/sources.json
for variant in internal mixed mixed-pilot; do
    mkdir -p "$variant"
    for part in fit dev; do cp "standalone-spans/$part.txt" "$variant/"; done
    python ../../experiments/train_attention.py runtime "$variant" compact/reviser.gguf compact/neural.json "--joint-$variant"
done
python ../../experiments/test_mixed.py runtime standalone-spans compact/reviser.gguf \
    candidates/placement-q8_0.gguf candidates/placement.json \
    diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel comparison.json internal mixed mixed-pilot
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --base mixed-pilot/attention-q8_0.gguf
```

The [comparison](../validation/sentence/standalone/README.md#mixing-placement-supervision-inside-words) verifies source and export hashes and checks the floating-point and quantized outputs before scoring. It runs the three experiments and their baseline with identical spelling options and no samples from the target editions. The paired intervals resample complete reports within each book. They describe variation within the measured panel.

### Optional fatḥatan on final alif

Some editions write fatḥatan on the final alif. With the mixed model using pilot-guided endings, use the following experimental option only after checking that convention on a separate sample. The [four-panel comparison](../validation/sentence/standalone/README.md#optional-fatḥatan-on-final-alif) found both gains and losses.

```sh
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --final-tanwin --base mixed-pilot/attention-q8_0.gguf
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh --vowel-spelling --final-tanwin --base mixed-pilot/attention-q8_0.gguf
python ../../experiments/test_final_alif.py runtime standalone-spans candidates/placement-q8_0.gguf candidates/placement.json ./crispnlp-tashkeel final-alif.json
python ../../experiments/test_final_alif.py runtime standalone-spans mixed-pilot/attention-q8_0.gguf mixed-pilot/attention.json ./crispnlp-tashkeel mixed-alif.json
```

The option checks bare final alif after a bare letter or a letter carrying shadda alone. It leaves alif after wāw alone. It adds fatḥatan only if that is the model's highest scoring nonempty label. The check uses the scores from the same forward pass. Omit `--final-tanwin` for standard spelling. The flag must follow `--vowel-spelling` and precede `--base`. It cannot be used with the compact pair or revision mode.

### Choosing among nonempty marks

Use the same files as in [mixed supervision](#mixing-placement-supervision-inside-words). The conditional run keeps the mixed internal targets and pilot-guided endings. On every supplied nonempty mark, add half the cross entropy over just the nonempty labels. This also covers marks the pilot left out. A bare or ignored reference contributes no extra loss. The original 1.5 multiplier on word endings applies to both terms.

Use the same seed for both objectives in a comparison. It initializes the attention blocks. The shuffled training batches and dropout use that seed plus one. The commands below run two pairs. For the first baseline we reused the original mixed Q8 and training metadata from the preceding experiment, whose implicit seed was 291231.

```sh
cmp compact/sources.json standalone-spans/sources.json
for seed in 291231 291235; do
    for mode in mixed-pilot conditional; do
        dir="$mode-$seed"
        mkdir "$dir"
        for part in fit dev; do cp "standalone-spans/$part.txt" "$dir/"; done
        python ../../experiments/train_attention.py runtime "$dir" compact/reviser.gguf compact/neural.json \
            "--joint-$mode" --seed "$seed"
    done
    python ../../experiments/test_conditional.py runtime standalone-spans compact/reviser.gguf \
        "mixed-pilot-$seed/attention-q8_0.gguf" "mixed-pilot-$seed/attention.json" "conditional-$seed" \
        diacritics/libcrispembed-diacritizer.so ./crispnlp-tashkeel "compare-$seed.json"
done
```

The [native comparison](../validation/sentence/standalone/README.md#choosing-among-nonempty-marks) runs each single file with `--vowel-spelling --final-tanwin --base`. Keep the training directories for export checks. The `fixed` diagnostic takes the rendered positions from the mixed model and fills them with the conditional model's highest scoring nonempty labels. It needs both files. The `ranks` counts use reference labels to test whether a correct reading is among the alternatives. They measure headroom only. No reference labels enter either decoder.

### CPU spelling and checkpoint averaging

Repeat `--joint-placement` on CPU with the original seed and keep the result in `cpu-placement`. Combine that model with the two T4 runs sharing its initialization. The [averaging experiment](../validation/sentence/standalone/README.md#cpu-spelling-and-checkpoint-averaging) verifies all three hashes, dequantizes the parameters, takes their arithmetic mean and exports one new model. The output directory must be new.

```sh
mkdir cpu-placement
for part in fit dev; do cp "standalone-spans/$part.txt" cpu-placement/; done
CUDA_VISIBLE_DEVICES="" python ../../experiments/train_attention.py runtime cpu-placement \
    compact/reviser.gguf compact/neural.json --joint-placement
python ../../experiments/test_final_alif.py runtime standalone-spans cpu-placement/attention-q8_0.gguf \
    cpu-placement/attention.json ./crispnlp-tashkeel cpu-alif.json
python ../../experiments/average_attention.py standalone-spans runtime diacritics/libcrispembed-diacritizer.so \
    ./crispnlp-tashkeel average mixed-pilot-291231/attention-q8_0.gguf mixed-pilot-291231/attention.json \
    cpu-placement/attention-q8_0.gguf cpu-placement/attention.json \
    conditional-291231/attention-q8_0.gguf conditional-291231/attention.json
```

All scored single files use the same C++ interface. For example, to run the second conditional checkpoint on normalized text, use

```sh
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --vowel-spelling --final-tanwin --base conditional-291235/attention-q8_0.gguf
```

### Contextual ranking with one Q8 model

For routine decoding keep the single-file command above. Neither [tested scorer](../validation/sentence/standalone/README.md#complete-words-after-spelling) improved aggregate exact words on the 259 reports.

This experiment uses the [conditional run](#choosing-among-nonempty-marks) with seed 291235, its metadata and the corresponding native comparison. Work in the same build directory with a newly prepared `standalone-spans` tree. Use fresh output directories for the folds and ranker. The training file has only role tags, so preserve the source and row order emitted by `standalone_data.py`.

```sh
bash ../../experiments/standalone.sh --build-only
cmp standalone-spans/sources.json ../../validation/sentence/standalone/spans/sources.json
python ../../experiments/context_folds.py runtime standalone-spans folds
model=conditional-291235/attention-q8_0.gguf
python ../../experiments/train_context_rank.py runtime standalone-spans folds "$model" \
    conditional-291235/attention.json ./crispnlp-tashkeel rank
g++ -std=c++17 -O3 -Wall -Wextra ../../experiments/test_context_rank.cpp -o rank-test
python ../../experiments/test_context_rank.py runtime standalone-spans "$model" rank \
    ./crispnlp-tashkeel ./rank-test ../../experiments/restore_arabic.sh compare-291235.json
python ../../experiments/train_context_rank.py runtime standalone-spans folds "$model" \
    conditional-291235/attention.json ./crispnlp-tashkeel guided --guided
python ../../experiments/test_context_rank.py runtime standalone-spans "$model" guided \
    ./crispnlp-tashkeel ./rank-test ../../experiments/restore_arabic.sh compare-291235.json
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --context-rank rank/selected.txt "$model"
echo 'إنما الأعمال بالنيات' | bash ../../experiments/restore_arabic.sh --context-rank rank/joint.txt "$model"
```

The two proxy taggers start from the same 192-wide recurrent network trained for eight epochs on screened Hadith API passages. Each adapts for six epochs on one of the two related works, then predicts the other. The shared stage excludes overlaps with both works. Adaptation excludes overlaps with the work being predicted. Screening uses the same normalized full passages and eight-word spans as corpus preparation. The pilot split is omitted from both stages. This produces training examples for the scorer without using the final model's own in-sample predictions.

The `--guided` follow-up changes the scorer targets only. The original pilot supplies mark positions on the training works. Use the reference label when both supply marks and the pilot label when the reference is bare. No pilot file is needed to run the resulting decoder.

For each letter, the scorer uses character identity and the original mark probabilities at that position and up to three positions on either side. Spaces have a character feature and no probabilities. Context ends at report boundaries. A 96-unit ReLU layer predicts 15 score adjustments. Train for six epochs with cross entropy plus half the loss conditional on a supplied mark, weighting endings by 1.5. The final model considers the three strongest nonempty candidates and a separate bare decision. Independent multipliers control which mark wins and whether the letter receives a mark. The usual long-vowel and guarded final-alif spelling rules run last.

The [comparison](../validation/sentence/standalone/README.md#contextual-ranking-with-one-q8-model) includes the development winner (`selected.txt`) and a fixed half-strength joint correction (`joint.txt`). Each command needs one sidecar file and one GGUF. The C++ test executable checks intermediate scores and is unnecessary for normal inference. For repeated runs the trainer accepts a final optional development score file and the evaluator accepts an optional directory of `PANEL.bin` files. Generate these only with `probe-marks` on exactly the same model and normalized inputs in report order.

To audit changes before spelling, cache native scores and run the two audits. The audit evaluates the half-strength placement correction against the original reference in both runs. Its counts are per letter. It does not evaluate the selected decoder.

```sh
mkdir probes
for panel in dev initial fresh reserve; do
    cut -f2 standalone-spans/"$panel.txt" | sed -E 's/:[0-9a-f]+//g' | \
        ./crispnlp-tashkeel probe-marks "$model" >"probes/$panel.bin"
done
for dir in rank guided; do
    python ../../experiments/audit_context_rank.py runtime standalone-spans folds "$dir" probes
done
```

### Adapting Ichkil for one-file Arabic inference

This optional path starts from Maaouia BenHamed’s [Ichkil 0.3.0](https://huggingface.co/ichkil/ichkil). The trainer checks the [pinned GGUF conversion](https://huggingface.co/cstr/ichkil-GGUF/tree/e34a516ccb4105939ac611bb1b665117f8563358) by SHA-256 and saves the [MIT notice](https://huggingface.co/cstr/ichkil-GGUF/blob/e34a516ccb4105939ac611bb1b665117f8563358/LICENSE) with each adaptation. Retain the notice, the training source credits and applicable data terms. The weights remain research artifacts.

Run in `out/sentence` with the pinned runtime and the screened span split. Prepare the split only once. The full model uses 5,557,296 trainable parameters. For the classifier comparison append `--head` and choose a different output directory.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/standalone_data.py runtime standalone-spans --spans
cmp standalone-spans/sources.json ../../validation/sentence/standalone/spans/sources.json
lib=diacritics/libcrispembed-diacritizer.so
python ../../experiments/adapt_ichkil.py runtime standalone-spans "$lib" full
python ../../experiments/test_adapt_ichkil.py runtime standalone-spans ./crispnlp-tashkeel spelling.json
python ../../experiments/test_adapt_ichkil.py runtime standalone-spans ./crispnlp-tashkeel full-native.json --adapted full
python ../../experiments/test_adapt_transfer.py runtime ./crispnlp-tashkeel full transfer.json
python ../../experiments/test_adapt_transfer.py runtime ./crispnlp-tashkeel full complete.json --complete
```

The default transfer check samples 120 reports. The optional complete check evaluates all 954, including the same 120. It also reports the other 834 separately. Both modes use the same fixed seed and inventory. The complete run uses four single-threaded native processes and restores report order before scoring.

For inference, provide one normalized unpointed report per line. The C++ wrapper calls the native CrispEmbed restorer using the model’s own window and 16 output labels. This needs just the adapted GGUF and the compiled runtime. The older `--base` decoder expects 15 labels.

```sh
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh --reader-spelling full/adapted-q8_0.gguf
```

Use `./crispnlp-tashkeel compare-spelling MODEL` for raw and styled output separated by a tab. For timing repeated comparisons the evaluator accepts `--baseline-cache DIRECTORY` containing this output from the pinned original Q8 as `PANEL.base` in the exact report order. Generate it anew for each runtime and input revision. The evaluator independently replays the spelling changes and checks word alignment. [Results and limitations](../validation/sentence/standalone/README.md#arabic-domain-adaptation).

The separate distillation experiment starts from the [second conditional checkpoint](#cpu-spelling-and-checkpoint-averaging). It keeps the 15-label CrispNLP architecture and uses Ichkil only for supervision. Run this to reproduce the regression.

```sh
prev=conditional-291235/attention-q8_0.gguf
python ../../experiments/distill_arabic.py runtime standalone-spans "$prev" conditional-291235/attention.json "$lib" student
python ../../experiments/test_distill_arabic.py runtime standalone-spans ./crispnlp-tashkeel "$prev" student student-native.json
```

### Distilling vowel choices

Use the [screened inputs and runtime](#adapting-ichkil-for-one-file-arabic-inference) and the [second conditional model](#choosing-among-nonempty-marks). The two training runs start from the same 15-label Q8. They use Ichkil F32 only during training. Each exported network fits the existing C++ single-file decoder. The [paired measurements](../validation/sentence/standalone/README.md#distilling-vowel-choices) distinguish results produced by this decoder from a diagnostic that needs the older model too.

```sh
prev=conditional-291235/attention-q8_0.gguf
meta=conditional-291235/attention.json
lib=diacritics/libcrispembed-diacritizer.so
python ../../experiments/distill_choices.py runtime standalone-spans "$prev" "$meta" "$lib" domain
python ../../experiments/distill_choices.py runtime standalone-spans "$prev" "$meta" "$lib" wide --wide
python ../../experiments/blend_choices.py runtime standalone-spans "$lib" "$prev" blend domain wide
set -- domain wide
if test -f blend/attention-q8_0.gguf; then set -- "$@" blend; fi
python ../../experiments/test_distill_choices.py runtime standalone-spans ./crispnlp-tashkeel "$prev" choices.json "$@"
python ../../experiments/test_adapt_ichkil.py runtime standalone-spans ./crispnlp-tashkeel teacher.json --student wide
```

The domain run uses the pilot and related sources. The wider run adds all seven screened Hadith API collections. At a scored position where both models predict a mark, the trainer retains the student's probability for leaving the letter bare and redistributes the rest over the fourteen marks. It matches marks by their Unicode strings. When the source supplies a mark, its one-hot distribution has 25% weight and Ichkil’s conditional probabilities have 75%. Where the source supplies no mark, the teacher determines all relative mark probabilities. At every other scored position the entire target distribution comes from the starting student. Masked context, padding, spaces and unscored words contribute no loss.

Both runs select the best trained epoch by unpadded development exact words. The separate CPU selection step tests the unchanged checkpoint, both trained files and four intermediate weights toward each trained file. It scores dequantized models before exporting a blend. Ties favor the first model evaluated, beginning with the unchanged one. The selection record in `blend/student.json` identifies the winner. An interior weight produces another GGUF and its own export checks. The student comparison verifies the input inventory and model hashes and runs the actual Q8 files with `--vowel-spelling --final-tanwin --base`. The final command compares the wide student directly with original Ichkil through the common native restorer, with and without identical reader spelling. This path omits the 15-label decoder’s extra final-alif vote.

### Ranking complete readings from three vowel choices

This optional C++ decoder uses the [second conditional Q8 checkpoint](#choosing-among-nonempty-marks). Inference needs the GGUF and one binary file containing context counts and 49 coefficients. It runs in C++ without a teacher or Python. The [paired test](../validation/sentence/standalone/README.md#ranking-complete-readings-from-three-vowel-choices) compares the new decoder to the same file with `--vowel-spelling --final-tanwin`.

From the experiment directory with the screened span split and pinned runtime, run the following commands on a CPU worker. The output directory must be new.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_standalone.py ./crispnlp-tashkeel
python ../../experiments/test_word_beam.py ./crispnlp-tashkeel
prev=conditional-291235/attention-q8_0.gguf
python ../../experiments/train_word_beam.py runtime standalone-spans "$prev" \
    conditional-291235/attention.json ./crispnlp-tashkeel beam
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam beam/ranker.bin "$prev"
```

The trainer runs `beam-counts` on the training split, obtains Q8 scores with `beam-scores`, and uses `beam-features` to enumerate readings. It verifies the beam independently, fits coefficients on the 86 development reports, then compares every selected line with the native command. Check the ranker and GGUF digests against `beam/beam.json` before using them together. The ranker is specific to one checkpoint.

Each marked letter contributes up to three nonempty labels. The beam retains up to 12 complete readings by cumulative loss of neural score. It preserves the bare positions and any final tanwin added by the spelling policy. The ranking features measure internal and final score gaps, edit counts and evidence for complete and internal readings. The count table stores 64-bit fingerprints and counts for observations occurring at least three times. It includes whole words, their neighbors, prefixes, suffixes and ending patterns. A fingerprint collision would merge evidence. Treat the table as a training derivative subject to the source terms.

For the [full adaptation of Ichkil](#adapting-ichkil-for-one-file-arabic-inference), use the matching `adapted.json` and select the reader configuration. This records the model's character IDs, output label mapping and window size in the ranker. The training check requires exact agreement with `--reader-spelling` before ranking. Use the same inference command with the new pair of files.

```sh
python ../../experiments/train_word_beam.py runtime standalone-spans \
    full/adapted-q8_0.gguf full/adapted.json ./crispnlp-tashkeel reader-beam --reader
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam reader-beam/ranker.bin full/adapted-q8_0.gguf
```

The compact file starts with `CWB1`, a 32-bit entry count and 49 binary64 weights. Each of 65,536 buckets starts with its 32-bit size. An entry contains the remaining 48 fingerprint bits and a one-byte count. A count byte of 255 introduces an exact 32-bit count. Fields use little-endian order. A reader ranker prepends `CWR1`, a 16-bit window size, the number of input IDs in one byte, the input IDs and fourteen mark IDs, one byte each.

### Pruning the word table and tuning edit costs

Use the screened split, executable and fitted files from the preceding section. Run on a Linux CPU worker. For the adapted reader, use `reader-beam` and its matching GGUF, then choose a separate output directory. The script reads `beam.json`, `ranker.bin` and `model.gguf` from the same directory.

```sh
cp "$prev" beam/model.gguf
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/test_beam_penalties.py
python ../../experiments/tune_word_beam.py runtime standalone-spans \
    ./crispnlp-tashkeel beam tuned
python ../../experiments/bench_word_beam.py standalone-spans \
    ./crispnlp-tashkeel beam tuned
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam tuned/compact.bin beam/model.gguf
```

The two output files, `full.bin` and `compact.bin`, use the existing native format. The smaller file retains counts of at least 12. Both refit the 49 coefficients and apply separate costs per changed internal or final letter. A negative cost favors editing. Only the five development folds select costs. The script checks the previous results and verifies both new files by decoding every report with the executable. The optional `--cache` takes the raw `beam-scores` output per panel as `PANEL.bin` and a `beam-cache.json` manifest. The manifest records SHA-256 digests under `model` and `panels.PANEL.{input,scores,base}`. All digests include the original byte sequence, including any trailing newline.

See the [paired results and Linux timings](../validation/sentence/standalone/README.md#smaller-tables-and-separate-edit-costs). In `penalties.json`, `panels` compares each output with the original ranker. The `effect` field isolates edit costs by comparing the same table with and without the selected costs. Each fold matrix has internal costs in rows and final costs in columns. `bench.json` records three fresh processes per configuration after a warm-up, including model loading. Run the benchmark separately from the training interpreter to keep inherited memory small.

For the direct comparison, place the independent and adapted results in `tuned` and `reader-tuned`. Each needs the matching `model.gguf`, `full.bin` and `penalties.json`. This check fetches the pinned Ichkil Q8 reference, verifies its digest and runs five C++ decoders on each panel. It uses each deployed spelling policy. The adapted model and original Ichkil share reader spelling.

```sh
cp beam/model.gguf tuned/
cp reader-beam/model.gguf reader-tuned/
python ../../experiments/test_beam_reference.py runtime standalone-spans \
    ./crispnlp-tashkeel tuned reader-tuned beam-reference.json
```

### Learning context for competing readings

The optional context scorer learns from the screened training split. It uses two unpointed words on either side to distinguish readings with identical mark positions. Run the [edit cost experiment](#pruning-the-word-table-and-tuning-edit-costs) first. Use `tuned` and `reader-tuned` with the matching `model.gguf`, `full.bin` and `penalties.json` in each directory. A single context model serves both rankers. Each selects its own strength.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_word_beam.py ./crispnlp-tashkeel
python ../../experiments/test_beam_context.py ./crispnlp-tashkeel
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/train_beam_context.py standalone-spans context
python ../../experiments/evaluate_beam_context.py runtime standalone-spans \
    ./crispnlp-tashkeel tuned context independent-context
python ../../experiments/evaluate_beam_context.py runtime standalone-spans \
    ./crispnlp-tashkeel reader-tuned context adapted-context
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam independent-context/ranker.bin tuned/model.gguf
```

Each output directory must be new. An optional final argument to the evaluator supplies the corresponding [score cache](#pruning-the-word-table-and-tuning-edit-costs). The evaluator checks the pinned source and model digests, independently reconstructs training support from strings, compares PyTorch score differences with native scores and decodes each panel in C++. It also compares the decoded output with [original Ichkil](#adapting-ichkil-for-one-file-arabic-inference). Check `evaluation.json` for `selection.strength` before using the file. If development selects zero, the evaluator writes a diagnostic file with weight 0.5 and the previous full ranker remains the selected decoder.

The native `CWB2` file keeps the count and coefficient layout of `CWB1` with the same optional reader header. After the last bucket it appends a little-endian binary64 strength and a `BCX1` model with little-endian binary32 tensors. The tensors in order are 16,384 by 24 input embeddings, a 24 by 96 projection, 24 biases and 8,192 by 24 output embeddings. No extra inference library or model file is required. The counts and weights remain training derivatives subject to the same source terms. See the [context comparison](../validation/sentence/standalone/README.md#learning-context-for-competing-readings).

To reproduce the error audit with a cache from the evaluator, place the matching `model.gguf` and `context.json` alongside `ranker.bin` and `evaluation.json`. The two caches differ. Use `beam-scores RANKER MODEL` with the original normalized input bytes to obtain each panel's binary scores. The cache manifest also needs the digest of the original single-file decoded lines with their final newline. The independent single-file mode uses `--vowel-spelling --final-tanwin --base`. The adapted model uses `--reader-spelling`.

```sh
cp tuned/model.gguf context/context.json independent-context/
cp reader-tuned/model.gguf context/context.json adapted-context/
python ../../experiments/audit_beam_context.py runtime standalone-spans \
    ./crispnlp-tashkeel independent-context independent-cache independent-audit.json
python ../../experiments/audit_beam_context.py runtime standalone-spans \
    ./crispnlp-tashkeel adapted-context adapted-cache adapted-audit.json
```

The audit checks the frozen model's decoded counts. For each previous error it records only the first obstacle to recovery, including whether any development grid value can produce the correct reading. This is a per-word diagnostic with access to the answer. It never selects a weight on the comparison reports.

### Shared letter patterns for rare readings

This optional scorer predicts the nonempty mark at each position where the Q8 model placed a mark. It can compare readings missing from the lexical count table. The choice of strength depends on whether the original Q8 reading occurs in that table. The [evaluation](../validation/sentence/standalone/README.md#shared-letter-patterns-for-rare-readings) separates both groups and checks the words blocked by the earlier support rule.

Start from the [context experiment](#learning-context-for-competing-readings) and its screened span split. Use the independent ranker selected there and the adapted reader's earlier full table. For the independent parent, `independent-context` needs `model.gguf`, `ranker.bin`, `evaluation.json` and `penalties.json`. The `reader-tuned` parent needs `model.gguf`, `full.bin` and `penalties.json`. Use a new directory for each output.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_word_beam.py ./crispnlp-tashkeel
python ../../experiments/test_beam_context.py ./crispnlp-tashkeel
python ../../experiments/test_beam_patterns.py ./crispnlp-tashkeel
cp tuned/model.gguf tuned/penalties.json independent-context/
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/train_beam_patterns.py standalone-spans shared
python ../../experiments/evaluate_beam_patterns.py runtime standalone-spans \
    ./crispnlp-tashkeel independent-context shared independent-patterns
python ../../experiments/evaluate_beam_patterns.py runtime standalone-spans \
    ./crispnlp-tashkeel reader-tuned shared adapted-patterns
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam independent-patterns/ranker.bin independent-context/model.gguf
```

The evaluator accepts the matching score cache as an optional final argument. It verifies the parent artifacts, independently reconstructs training support from strings, checks C++ score differences against PyTorch, verifies all decoded lines and runs original Ichkil. In `pattern-evaluation.json`, `selection.strengths` gives the unsupported and supported strengths in that order. If both values are zero the parent remains selected and the evaluator writes a diagnostic pair with strengths 0.125. The `breakdown` section tracks corrected and lost words per group. It separately counts recoveries from each category of previously fixed scores.

For inference check `model` and `sha256` in the report against the GGUF and ranker. The C++ ranker file inserts `CWP1` after the optional reader header, followed by two little-endian binary64 strengths and a `BPT1` network. This network contains binary32 tensors in little-endian order, with a 32,768 by 24 embedding table, a 64 by 120 hidden projection, 64 biases, a 14 by 64 output projection and 14 biases. The prior `CWB1` or `CWB2` payload follows unchanged. Inference uses the same native executable and library. Retain the previous model credits and source terms, including the Ichkil license for adapted weights.

### Using the mark network without a count table

The compact independent decoder uses only the conditional Q8 checkpoint and `compact.bin`. It scores the same candidates by combining Q8 gaps with mark score differences for internal and final letters. The `CWM1` file contains two little-endian binary64 strengths in that order, then the same `BPT1` network. It omits all word counts and context parameters.

To reproduce the [comparison and CPU benchmark](../validation/sentence/standalone/README.md#mark-network-without-a-count-table), run the preceding experiment first. The evaluator needs the full ranker for its paired comparison. The inference command needs only the new compact file and its matching GGUF alongside the native executable and library.

```sh
cp tuned/model.gguf tuned/beam.json independent-patterns/
python ../../experiments/evaluate_compact_patterns.py runtime standalone-spans \
    ./crispnlp-tashkeel independent-patterns shared compact-patterns
python ../../experiments/bench_word_beam.py standalone-spans \
    ./crispnlp-tashkeel independent-patterns compact-patterns
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam compact-patterns/compact.bin tuned/model.gguf
```

The evaluator accepts the independent score cache as an optional final argument. Verify both digests in `compact-patterns.json`. Its `panels` section compares the new file with the GGUF alone, `ranked` compares the full ranker with the GGUF alone and `comparison` compares the new file with the full ranker. In `bench.json`, `published` refers to the full shared-pattern ranker.

### Transfer to two Tashkeela works

This is a private research recipe. Review the [pinned inventory](https://github.com/CrispStrobe/CrispFolio/blob/3ff113de0e25ff1dd6245eaef63c903d19d373f7/tool/arabic_vocalized_index.json) and [source notices](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/d8a3617712e58f884c149fa19067125a92e490b5/licenses/tashkeela-0.3) before reuse. The six files come from Taha Zerrouki and Amar Balla, [Tashkeela v0.3](https://doi.org/10.1016/j.dib.2017.01.011), GPL-2.0-only. The inventory flags commercial training for separate review. Keep texts, intermediate splits and weights out of the public tree.

Start with the screened `standalone-spans` data and the two decoders from [shared patterns](#shared-letter-patterns-for-rare-readings) and [compact scoring](#using-the-mark-network-without-a-count-table). The following commands also fetch the original Ichkil Q8 reference with a pinned digest.

```sh
cp tuned/model.gguf standalone-spans/sources.json compact-patterns/
cp reader-tuned/model.gguf adapted-patterns/
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/transfer_data.py runtime standalone-spans split
python ../../experiments/train_transfer.py runtime ./crispnlp-tashkeel \
    standalone-spans split compact-patterns transfer
python ../../experiments/evaluate_transfer.py runtime ./crispnlp-tashkeel \
    standalone-spans split compact-patterns adapted-patterns transfer
python ../../experiments/test_transfer_readers.py runtime ./crispnlp-tashkeel \
    split independent-patterns reader-tuned transfer/transfer-readers.json
```

The [transfer study](../validation/sentence/standalone/README.md#transfer-to-two-tashkeela-works) keeps the Q8 model, mark positions and CWM1 strengths fixed. Both arms start from the same compact network. Each epoch uses every new marked position once in the mixed arm and substitutes the same number of randomly drawn old positions in the replay arm. Both receive the same additional old positions, drawn without replacement and disjoint from the substitution set. Use seed 301230, batches of 4,096 positions, AdamW at 0.001 and two epochs. Choose by exact native development words, preferring the earlier epoch on ties. Compare the best of each with the unchanged parent, preferring the parent then replay on ties. Report both arms even if development rejects them. The 259 reports and both new works are evaluation only. In the evaluation JSON, `ranked` denotes the adapted reader's diagnostic shared-pattern scorer. In the separate reader comparison, `full` is the development-selected adapted table and `independent` uses the selected independent shared-pattern scorer. The two jobs must agree on every matched-spelling Ichkil versus adaptation count.

### Joint letter scores for the independent decoder

Use the [screened private research split and source notices](#transfer-to-two-tashkeela-works) above. The same restrictions apply to this experiment. Keep the four training works separate from both reserved works. Use the independent Q8 checkpoint and its selected `independent-patterns/ranker.bin` for the comparison.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_joint_letters.py ./crispnlp-tashkeel
mkdir joint-training
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/train_joint_letters.py standalone-spans split joint-training
python ../../experiments/evaluate_joint_letters.py runtime ./crispnlp-tashkeel \
    standalone-spans split independent-patterns joint-training joint-eval
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --joint-letters joint-eval/plain.bin independent-patterns/model.gguf
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --joint-letters joint-eval/ranked.bin independent-patterns/ranker.bin independent-patterns/model.gguf
```

The Python trainer uses only the unpointed word, two words on either side and a source category. It includes bare letters of scorable words. It excludes entirely unmarked words and words with unrecognized mark combinations from supervision. The four source categories are pilot, related, Hadith API and Tashkeela. The native decoder uses the pilot category uniformly. The trained network has 32,768 shared embeddings of width 32, seven groups of four hashed inputs, a 96-unit ReLU layer and 15 logits.

The `CJL1` file contains two little-endian float32 strengths for placement and choice followed by the `JLT1` network. All weights are stored as little-endian float32 in embedding, hidden and output order, with biases after their respective matrices. The first strength adds the auxiliary bare score minus the highest auxiliary mark score to the Q8 bare logit, scaled by the strength. The second adds scaled gaps from that highest auxiliary mark to the 14 Q8 mark scores. The decoder shifts those 14 scores together to preserve the original nonempty peak. It then applies spelling and optionally ranks complete readings.

The [native comparison](../validation/sentence/standalone/README.md#joint-letter-scores-for-the-independent-decoder) selects each configuration independently on development. The grid includes zero on both axes. If both selected strengths are zero, the exported file tests 0.125 on each axis for diagnosis. Check `selection.best` and `selection.tested` before using the file. The experimental `joint-scores` and `beam-replay` commands check letter scores and final decisions offline. Normal inference uses only the native executable, library and matching model files.

### Matching the Tashkeela source convention

The source comparison reuses the same network and Q8 model. It changes the category from pilot to Tashkeela and selects the two mixing weights on two more works. The [source study](../validation/sentence/standalone/README.md#matching-the-tashkeela-source-convention) uses the same [screening and private research conditions](#transfer-to-two-tashkeela-works) for all four extra works.

```sh
mkdir joint-source
python ../../experiments/test_joint_source.py runtime ./crispnlp-tashkeel \
    standalone-spans split independent-patterns joint-training joint-eval joint-source
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --joint-letters joint-source/tashkeela.bin independent-patterns/model.gguf
```

The `CJT1` header requests Tashkeela features. It has the same layout as `CJL1`. The two files use identical network weights. The `source_only` comparison keeps the pilot-model strengths and switches the category. The `pilot` comparison includes recalibration as well. The other comparisons use the unchanged Q8 or original Ichkil with reader spelling. No evaluation work determines which convention the executable uses.

### Fitting the joint decoder to a pointed sample

The C++ `fit-joint` command reads one normalized, pointed Arabic report per line. Supply a separate calibration sample from the target edition. Completely bare words provide context and do not vote. Reserve different passages for evaluation. This command stores the selected weights and repeated corrections in a small text profile, which can include words from the sample. Keep the profile private when the sample is private.

```sh
tool=../../experiments/restore_arabic.sh
net=joint-source/tashkeela.bin
bash "$tool" fit-joint "$net" tuned/model.gguf < sample.txt > independent.profile
echo 'إنما الأعمال بالنيات' | bash "$tool" --joint-profile independent.profile "$net" tuned/model.gguf

bash "$tool" fit-joint "$net" reader-tuned/full.bin reader-tuned/model.gguf \
    < sample.txt > reader.profile
echo 'إنما الأعمال بالنيات' | bash "$tool" --joint-profile reader.profile "$net" \
    reader-tuned/full.bin reader-tuned/model.gguf
```

The same `--joint-letters` command now also accepts a matching adapted reader ranker and GGUF. Use the same network, ranker and GGUF at calibration and inference. Profile headers check the source category and decoder type, without embedding a model hash. The first line holds the spelling policy and version (`crisp-joint-1` for standard spelling or `crisp-joint-raw-1` to skip it), source, layout (0 for unranked Q8, 1 for ranked Q8 or 2 for ranked reader), placement and choice weights. The remaining lines use the existing edition correction format. To transfer only the weights, retain the first line and replace the rest with `crisp-edition-1 0 0`.

Each candidate uses native windowing, label alignment, spelling and optional ranking. The grid crosses 0, 0.125, 0.25, 0.5, 1 and 2 for placement and choice. Each pair is evaluated with and without the usual spelling transformations, for 72 combinations. Ties in exact word matches prefer the usual spelling, then the lowest placement and then lowest choice weight. Repeated word and stem edits need two observations and 80% agreement. Local letter edits need four observations and 90% agreement. Unchanged labels count in both denominators. These thresholds do not require distinct reports.

To reproduce the [fixed and same-edition comparisons](../validation/sentence/standalone/README.md#fixed-and-same-edition-joint-profiles), use the screened splits, Tashkeela network and independent and adapted full tables above. The additional four works carry the same [Tashkeela research conditions](#transfer-to-two-tashkeela-works). The private cache contains labels, reader outputs and score arrays. The repository retains only digests and aggregate counts.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/joint_panels.py runtime standalone-spans split joint-source batch
python ../../experiments/cache_joint_panels.py ./crispnlp-tashkeel \
    tuned reader-tuned joint-source batch
python ../../experiments/evaluate_joint_profiles.py runtime ./crispnlp-tashkeel \
    batch joint-source tuned reader-tuned profiles
python ../../experiments/evaluate_joint_profiles.py --auto runtime ./crispnlp-tashkeel \
    batch joint-source tuned reader-tuned automatic
python ../../experiments/summarize_joint_profiles.py automatic/joint-auto.json
```

The first evaluation forces standard spelling with the experimental executable's `fit-joint-styled` command. The second runs the regular `fit-joint` command and includes an original Ichkil comparison with equal access to the sample. It uses the same spelling selection and repeated corrections on Ichkil outputs. The two profiles in each output directory use the shared calibration works. Remove the edit section as above to reproduce the fixed comparison. The same-edition comparison fits a separate temporary profile for each work using the first fifth of its sampled passages and tests only the remaining passages.

### Training on the expanded Tashkeela sample

Use the [same screened inputs and score cache](#fitting-the-joint-decoder-to-a-pointed-sample) and the [Tashkeela terms](#transfer-to-two-tashkeela-works) above. This recipe reproduces the [comparison of two training mixtures and their average](../validation/sentence/standalone/README.md#expanding-the-tashkeela-training-sample). The screen first reproduces the calibration sample and checks its SHA-256 against the existing cache. It protects all passages from both calibration works and eight evaluation works before removing the cap on training spans.

```sh
python ../../experiments/expand_joint_data.py runtime standalone-spans split batch/joint-cache.json expanded
mkdir -p expanded-mixed expanded-specialist
python ../../experiments/train_joint_letters.py standalone-spans expanded expanded-mixed --expanded
python ../../experiments/train_joint_letters.py standalone-spans expanded expanded-specialist --expanded --specialist
mv expanded-specialist/joint.bin expanded-specialist/special.bin
mv expanded-specialist/joint-fit.json expanded-specialist/special-fit.json
python ../../experiments/evaluate_expanded.py runtime ./crispnlp-tashkeel batch joint-source \
    tuned reader-tuned automatic/joint-auto.json expanded-mixed expanded-specialist comparison
```

The mixed model retains the original training schedule and pilot development set. The specialist trains only on the screened Tashkeela spans, selecting the best of six epochs on the two calibration works. Each decoder independently chooses the highest calibration count across the earlier scorer, expanded mixture, specialist and average, in that tie order. The report records that choice as `selected`. It also records the highest scoring new candidate as `tested` for the same-edition comparison, even if the earlier scorer wins.

The evaluation writes three private networks named `expanded.bin`, `specialist.bin` and `average.bin`, with corresponding fixed profiles for each decoder. Use matching files together. For example, to run the average on independent Q8, use

```sh
echo 'إنما الأعمال بالنيات' | bash ../../experiments/restore_arabic.sh --joint-profile \
    comparison/independent-average.profile comparison/average.bin tuned/model.gguf
```

To export a scorer directly from training, the standard-library packer checks each network against the adjacent `*-fit.json` receipt. It needs no reference reader, test data or PyTorch installation. Omit the second input for a single scorer. The exported weights start at 1 for both adjustments. Use a separate pointed sample to fit them for the target edition.

```sh
python ../../experiments/pack_joint.py pair.bin expanded-mixed/joint.bin expanded-specialist/special.bin
bash ../../experiments/restore_arabic.sh fit-joint pair.bin tuned/model.gguf < sample.txt > pair.profile
bash ../../experiments/restore_arabic.sh --joint-profile pair.profile pair.bin tuned/model.gguf < reports.txt
```

The C++ loader accepts a `CJT2` header followed by the same two little-endian float weights as `CJT1` and exactly two complete `JLT1` networks. It takes the arithmetic mean of their 15 logits per letter before computing either adjustment. The file costs 8,573,068 bytes and evaluates both networks on every word. Single-network files still use 4,286,540 bytes. The paired format also works with `fit-joint` for a new edition.

### Training a word-sequence scorer

Use the expanded training split, frozen score cache and paired letter networks from the preceding experiments. Run from the native build directory on a hosted CPU worker with PyTorch and NumPy. See the [word-sequence validation protocol](../validation/sentence/standalone/README.md#word-sequence-context).

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_sequence.py ./crispnlp-tashkeel
python ../../experiments/train_sequence.py standalone-spans expanded sequence-full
python ../../experiments/train_sequence.py standalone-spans expanded sequence-balanced --balanced
mv sequence-balanced/sequence.bin sequence-balanced/balanced.bin
mv sequence-balanced/sequence-fit.json sequence-balanced/balanced-fit.json
python ../../experiments/evaluate_sequence.py runtime ./crispnlp-tashkeel batch \
    tuned reader-tuned automatic/joint-auto.json comparison/expanded-eval.json \
    expanded-mixed expanded-specialist sequence-full sequence-balanced sequence-comparison
```

Both runs use the same screened pool of 3,118,491 supervised words and 12,070,847 letter labels from the original fit split and the expanded Tashkeela training text. Unmarked words can supply context. Full training uses each retained block once per epoch. Balanced training resamples blocks so the expected supervised word count per source is proportional to the square root of that source's count. The balanced receipt records the realized supervised word budget for each epoch. Both runs train for nine epochs and keep the checkpoint with the highest exact-word count on the same 8,057 calibration words.

The evaluator checks the earlier split and cache receipts and verifies the frozen two-network average against the earlier comparison. It chooses the full or balanced checkpoint by exact calibration count, with full first on ties. The C++ probes check the sequence and combined logits against the Python reference. Each decoder fits its own profiles on the shared calibration works and records the frozen average and both new candidates in `sequence-eval.json`. The report records the calibration winner as `selected` and the stronger new candidate as `tested`. The same-edition comparison retains the prior work partitions and scores the held-out portion after fitting on that work's sample.

A `CJS1` file contains two little-endian float adjustment weights and the float32 word-sequence network. The bidirectional LSTM reads blocks of up to 64 words and combines word context with local spelling features to predict 15 logits per letter. A `CJS2` file adds the two `JLT1` letter networks. It averages the `CJS1` logits with the arithmetic mean of the two letter networks before either adjustment, giving the sequence scorer half the weight.

Use the checkpoint selected by calibration in the packaging command. The example uses the full checkpoint path. Both model formats can fit an independent Q8 profile with the C++ CLI using a pointed sample from the target edition. Apply each profile with the scorer that produced it.

```sh
sequence=sequence-full/sequence.bin
python ../../experiments/pack_joint.py combined.bin expanded-mixed/joint.bin \
    expanded-specialist/special.bin --sequence "$sequence"
./crispnlp-tashkeel fit-joint "$sequence" tuned/model.gguf < sample.txt > sequence.profile
./crispnlp-tashkeel --joint-profile sequence.profile "$sequence" tuned/model.gguf < reports.txt
./crispnlp-tashkeel fit-joint combined.bin tuned/model.gguf < sample.txt > combined.profile
./crispnlp-tashkeel --joint-profile combined.profile combined.bin tuned/model.gguf < reports.txt
```

### Fitting word endings separately

The optional `fit-joint-split` command starts with the original 72-way spelling and weight search. It holds spelling fixed and adjusts placement and vowel choice on the final letter, keeping the earlier weights for internal letters. It then fits the internal pair with the selected ending pair fixed. Each step decodes the complete word through the same spelling and ranker path. Only an increase in exact calibration words changes the previous setting. The two passes form a coordinate search, with no claim of a global optimum.

Use the same combined model, ranker if applicable and base GGUF for fitting and inference. For independent Q8, run

```sh
tool=../../experiments/restore_arabic.sh
bash "$tool" fit-joint-split combined.bin tuned/model.gguf < sample.txt > split.profile
bash "$tool" --joint-profile split.profile combined.bin tuned/model.gguf < reports.txt
```

For the adapted reader, insert `reader-tuned/full.bin` between `combined.bin` and `reader-tuned/model.gguf` in both commands. The split header stores `crisp-joint-split-1` or `crisp-joint-split-raw-1`, source category, layout, internal placement and choice weights, then final placement and choice weights. Only the final pair applies to one-letter words. Internal weights use the original grid, and the final grid adds 3 and 4. The edition table follows unchanged and may contain private sample text. Earlier profiles still use the same pair throughout the word.

To reproduce the [paired comparison](../validation/sentence/standalone/README.md#separate-word-ending-weights), use the outputs from the sequence study above.

```sh
python ../../experiments/evaluate_endings.py runtime ./crispnlp-tashkeel batch \
    tuned reader-tuned sequence-comparison endings
```

The evaluator replays all 64 ending and 36 internal settings on the two shared calibration works, strips the lexical edits from the fixed profiles and checks final output against the native decoder. It also refits both methods on the same initial reports for each book and requires the original profiles to reproduce their stored hashes.

### Training a source-conditioned GRU

This experiment trains an independent base reader from scratch. Use the same runtime checkout, screened spans and expanded data as the sequence study. The [source conditions](#transfer-to-two-tashkeela-works) apply to all checkpoints. Run the two training steps on a CUDA worker with PyTorch, NumPy and the pinned runtime's GGUF export dependencies.

```sh
python ../../experiments/train_source_gru.py runtime standalone-spans expanded initial-gru
python ../../experiments/train_source_gru.py runtime standalone-spans expanded trained-gru \
    --specialize initial-gru
```

The first ten epochs use one learned vector per source group and train on whole words packed into blocks of at most 128 characters. The loss gives the last letter 1.35 times the weight of an internal letter. The second run restores the best checkpoint, verifies its calibration counts and trains for four more epochs on the Tashkeela training works. It uses the exact unpadded inference windows and counts only the center-owned letters of each overlap. Both stages select the earliest highest exact-word count on the same two calibration works. The export adds the Tashkeela vector to each input embedding. Native inference uses the existing GRU and attention implementation with no source input.

On a hosted CPU worker, use the same score cache, previous Q8 and combined network as in the word sequence comparison.

```sh
python ../../experiments/evaluate_source_gru.py runtime ./crispnlp-tashkeel \
    diacritics/libcrispembed-diacritizer.so batch tuned sequence-comparison trained-gru gru-comparison
```

The evaluator verifies the exports with a deterministic PyTorch probe, then compares native F32 and Q8 logits and raw outputs on the real calibration reports. It tests the new Q8 alone with spelling selected on those reports, then fits the combined scorer with the original 72-way search. It checks equivalent profile formats, rejects malformed profiles and replays the decoded output. The [results](../validation/sentence/standalone/README.md#source-conditioned-gru) compare the same eight works against the previous independent readers and Ichkil. Keep the weights, sample profiles and probe private.

To measure complementary errors, the same evaluator also averages the two independent Q8 logit arrays before adding the context adjustments. Both GGUFs must use the pilot's alphabet, class order and window layout. This option doubles the number of base readers and needs no Ichkil weights. The paired profile uses layout 3. Other layouts are rejected.

```sh
tool=../../experiments/restore_arabic.sh
joint=sequence-comparison/combined.bin
first=trained-gru/gru-q8_0.gguf
second=tuned/model.gguf
bash "$tool" fit-joint-pair "$joint" "$first" "$second" < sample.txt > pair.profile
bash "$tool" --joint-pair pair.profile "$joint" "$first" "$second" < reports.txt
```

As with single-reader profiles, the edition rules can contain words from the labeled sample. The fixed comparison strips those rules after fitting on shared calibration text. The same-edition comparison retains rules learned from the first fifth of reports per work.

### Calibrating the reader scores

Use this optional C++ path to learn how much to trust each model on an edition. The three arrays, in order, come from the earlier base reader, the source-conditioned GRU and the combined context scorer. Use normalized, whitespace-separated Arabic, one report per line. The sample must contain pointed words. Keep the sample disjoint from the reports you score. Start from the files in [the GRU experiment](#training-a-source-conditioned-gru).

```sh
tool=../../experiments/restore_arabic.sh
joint=sequence-comparison/combined.bin
gru=trained-gru/gru-q8_0.gguf
bash "$tool" fit-stack "$joint" tuned/model.gguf "$gru" < sample.txt > independent.profile
bash "$tool" --stack independent.profile "$joint" tuned/model.gguf "$gru" < reports.txt
```

For the adapted reader, pass its ranker before its base GGUF in both commands. This path requires Ichkil-derived weights. The independent path above uses no Ichkil weights or outputs.

```sh
bash "$tool" fit-stack "$joint" reader-tuned/full.bin reader-tuned/model.gguf "$gru" \
    < sample.txt > adapted.profile
bash "$tool" --stack adapted.profile "$joint" reader-tuned/full.bin reader-tuned/model.gguf "$gru" \
    < reports.txt
```

Use `fit-stack-scales` for the control with twelve learned weights and zero letter offsets. All three fitters subtract each network's highest nonempty score and clip the residuals to [−16, 16]. They learn a separate nonnegative weight for each reader, bare versus nonempty label, and final versus internal letter. A one-letter word uses final weights. The full model also learns a 15-label offset for word boundary position and each of the preceding, current and following letters. A zero neighbor denotes a word boundary. No reference marks enter inference.

The fitter minimizes summed cross-entropy over scored letters with quadratic penalties on weight changes and offsets. It uses 64 deterministic full-batch Adam updates. It chooses raw or styled spelling by exact sample words and fits the existing repeated-edit table. A saved `crisp-stack-1` profile records reader layout, spelling, 1,872 coefficients and the edition table. Use it with the same files in the same order. Keep profiles private because the table can contain sample words.

Use `fit-stack-choice` to preserve the raw bare-versus-marked decision of `fit-stack-scales`. It fits both models and stores the twelve scale-only coefficients after the letter offsets in a `crisp-stack-choice-1` profile. The decoder subtracts the best nonempty score in each fit. It takes the bare margin from the scale-only fit and the relative mark scores from the full fit. Spelling, ranking and edition edits can still change the final output. All three profiles load through `--stack`.

To reproduce the [comparison](../validation/sentence/standalone/README.md#calibrating-the-reader-scores) from the experiment build directory, run the following on a hosted CPU worker. The data and checkpoint paths match the previous GRU recipe. Only aggregate reports and hashes belong in version control.

```sh
python ../../experiments/test_calibration.py ./crispnlp-tashkeel
python ../../experiments/cache_reader_pair.py ./crispnlp-tashkeel batch sequence-comparison \
    trained-gru pair-cache
python ../../experiments/evaluate_calibration.py runtime ./crispnlp-tashkeel batch pair-cache \
    sequence-comparison trained-gru tuned reader-tuned \
    ../../validation/sentence/standalone/sequence calibrated
python ../../experiments/calibration_samples.py runtime ./crispnlp-tashkeel batch pair-cache \
    reader-tuned sensitivity
```

The cache binds native GRU and context logits to the earlier score cache. Replay interleaves three arrays of 15 little-endian float32 scores per letter, skipping spaces. The evaluator strips lexical edits from the fixed profiles. It compares all decoded outputs with a separate NumPy calculation followed by native spelling, optional ranking and independent edit replay. It also checks live GGUF fitting on two shared reports and live inference on the first report of each test partition.

### Using other occurrences of a word

The optional C++ vote decoder adjusts the choice among nonempty marks after [reader calibration](#calibrating-the-reader-scores). It can use training counts, other reports from the same document, and a disjoint pointed sample. It preserves the bare-versus-marked margin before spelling, ranking and edition edits. Normal `--stack` decoding is unchanged.

Run from the experiment build directory. Use the same [screened training spans and Tashkeela terms](#training-on-the-expanded-tashkeela-sample) as the GRU experiment. Each training line starts with a source name, followed by whitespace-separated `word:hex` pairs. An unscored word can supply context for its neighbors. The native trainer skips its labels. The table keeps spellings with two or more scored occurrences and directional word pairs with three or more.

```sh
tool=../../experiments/restore_arabic.sh
bash "$tool" train-support standalone-spans/fit.txt expanded/training.txt > support.txt
python ../../experiments/test_reading_votes.py ./crispnlp-tashkeel
```

A vote file starts with `crisp-votes-1` and eight strengths between zero and four. The first four apply to internal letters. The second four apply to the final letter, including one-letter words. In each group the order is exact spelling, adjacent pair, other reports, pointed sample. A dash in place of the table is valid when the four training strengths are zero. Optional lines after the header contain normalized pointed reports. Keep that file private. The following illustrates a document-only run with internal strength 0.5. Use the [measured settings](../validation/sentence/standalone/votes/votes.json) for the corresponding reader and calibration protocol when reproducing the comparison.

```sh
printf '%s\n' 'crisp-votes-1 0 0 0.5 0 0 0 0 0' > votes.txt
bash "$tool" --votes votes.txt - independent.profile sequence-comparison/combined.bin \
    tuned/model.gguf trained-gru/gru-q8_0.gguf < reports.txt
```

For the adapted reader use its profile and insert `reader-tuned/full.bin` before `reader-tuned/model.gguf` in place of `tuned/model.gguf`. Supply one document per process and one report per line. The decoder buffers the document only if either strength for other reports is positive. Both selected same-edition profiles process one report at a time. It sums the original label probabilities for exact spellings in **other reports only**, excluding every occurrence in the current report. No modified predictions enter those sums. For count `c` and total nonempty support `n`, each channel adds its strength times `log(1 + c / (0.5 + 0.02 n))` to a mark's score. It then restores the previous highest nonempty score. A one-report document has no peer evidence.

To export a measured profile, select the reader (`independent` or `adapted`) and mode (`fixed` or `local`). For `local`, append only the disjoint pointed reports used to fit that same stack profile. For `fixed`, use `fit-stack-scales` on the shared calibration reports and remove the lexical edits as shown below. Use `support.txt` as the second argument to `--votes` when reproducing these settings.

```sh
python3 - ../../validation/sentence/standalone/votes/votes.json independent fixed > votes.txt <<'PYTHON'
import json, sys
from pathlib import Path
path, reader, mode = sys.argv[1:]
weights = json.loads(Path(path).read_text())["models"][reader][mode]["weights"]
print("crisp-votes-1", *weights)
PYTHON
bash "$tool" fit-stack-scales sequence-comparison/combined.bin tuned/model.gguf \
    trained-gru/gru-q8_0.gguf < shared-pointed.txt > shared.profile
awk '/^crisp-edition-1 / {print "crisp-edition-1 0 0"; exit} {print}' shared.profile > fixed.profile
bash "$tool" --votes votes.txt support.txt fixed.profile sequence-comparison/combined.bin \
    tuned/model.gguf trained-gru/gru-q8_0.gguf < reports.txt
```

To regenerate the [held-out excerpt and paired comparison](../validation/sentence/standalone/README.md#evidence-from-repeated-words), use the two reader directories and caches from the preceding study. The evaluation takes a directory containing `independent/model.gguf`, `adapted/model.gguf`, `adapted/full.bin`, `combined.bin` and `gru-q8_0.gguf`. Populate it with the original files. The script verifies their hashes.

```sh
reports=../../validation/sentence/standalone
python ../../experiments/reserve_ilam.py runtime ./crispnlp-tashkeel standalone-spans \
    expanded batch sequence-comparison trained-gru tuned reader-tuned ilam
mkdir -p reference
cp "$reports"/sequence/{calibration,samples}.json "$reports"/votes/{table,votes}.json reference/
python ../../experiments/evaluate_reading_votes.py runtime ./crispnlp-tashkeel batch \
    pair-cache ilam support.txt models reference votes
cmp votes/votes.json reference/votes.json
python ../../experiments/calibration_samples.py runtime ./crispnlp-tashkeel batch pair-cache \
    reader-tuned votes reference support.txt
```

The cache and score probes are research tools. Store raw panels, fitted profiles and training tables separately from public aggregate reports.

### Fitting the GRU to a pointed sample

The [edition experiment](../validation/sentence/standalone/README.md#fitting-the-gru-to-an-edition) adapts the independent Q8 reader without changing its architecture. It requires the private `gru.pt`, `gru-probe.npz` and `gru-fit.json` from [GRU training](#training-a-source-conditioned-gru). Use the same pinned runtime and training terms. The fitter runs offline in PyTorch on CPU. The normal C++ reader loads the resulting GGUF.

Use one normalized, space-separated report per line. Keep sample and evaluation reports disjoint. Only words with at least one mark and no invalid labels contribute to the loss. All letters in such words count, including bare positions. Use complete pointing conventions where possible. A missing mark on a partially pointed word is treated as intentional.

```sh
tool=../../experiments/restore_arabic.sh
python ../../experiments/fit_gru_edition.py runtime trained-gru sample.txt edition --pointed
bash "$tool" --vowel-spelling --final-tanwin --base edition/gru-q8_0.gguf < reports.txt
```

Omit `--pointed` to read screened `source<TAB>word:hex …` reports. Use a fresh output directory and keep it private. To test a frozen profile, replace only the GRU file in the existing [stack](#calibrating-the-reader-scores) or [vote command](#using-other-occurrences-of-a-word). To refit the profile, repeat its calibration with the edition GGUF and the same sample. Avoid fitting on the scored suffix.

For storage across many editions, retain one original Q8 and one compact file per edition. The offline packer verifies that only the source digest and character lookup table changed. Restore produces a complete Q8 for the C++ CLI. It checks both the base and result hashes. Output paths must be unused.

```sh
pack=../../experiments/gru_edition_pack.py
python "$pack" pack trained-gru/gru-q8_0.gguf edition/gru-q8_0.gguf edition.cegru
python "$pack" restore trained-gru/gru-q8_0.gguf edition.cegru rebuilt.gguf
cmp edition/gru-q8_0.gguf rebuilt.gguf
```

To reproduce the comparisons, start with the inputs and model directory from [repeated words](#using-other-occurrences-of-a-word). The models directory also needs the same training support table. The evaluation uses native Q8 predictions, including the calibration reports used to refit a stack. Keep the score caches, exports and raw text private.

```sh
reports=../../validation/sentence/standalone
cp "$reports"/sequence/gru-fit.json "$reports"/votes/ilam.json reference/
cp support.txt models/
python ../../experiments/cache_gru_edition.py runtime ./crispnlp-tashkeel \
    diacritics/libcrispembed-diacritizer.so batch ilam trained-gru reference embedding
python ../../experiments/test_gru_edition.py runtime trained-gru embedding edition-pack.json
python ../../experiments/evaluate_gru_edition.py runtime ./crispnlp-tashkeel \
    batch pair-cache ilam embedding models reference edition-results
```

### Calibrating one GGUF in C++

The [single-reader comparison](../validation/sentence/standalone/README.md#calibrating-one-gguf-in-c) uses a 15-label independent GRU alone. The following path requires only the native executable, one compatible GGUF and a disjoint pointed sample. It uses no Python during profile fitting or inference. Use one normalized Arabic report per line. Protect the profile because the edit table can contain words from the sample.

```sh
tool=../../experiments/restore_arabic.sh
model=trained-gru/gru-q8_0.gguf
bash "$tool" fit-solo "$model" < sample.txt > original.solo
bash "$tool" --solo original.solo "$model" < reports.txt
```

For the frozen-profile experiment, keep `original.solo` and substitute the edition-specific Q8 in the second command only. For the refitted comparison, use the new Q8 in both commands. The offline embedding update above is optional. Every inference call opens just one GGUF.

The fitter uses the same offsets, spelling selection and repeated edits as `fit-stack`. It copies the one score vector into the two reader slots, whose initial weights are 0.5 each, and zeroes the context scores. Each report passes through the model once. The `crisp-solo-1` header prevents mixing these profiles with three-input profiles. Cached checks use `fit-solo-cache` and `solo-replay` with 15 little-endian float32 scores per letter, omitting spaces.

```sh
python ../../experiments/evaluate_solo.py runtime ./crispnlp-tashkeel batch pair-cache \
    ilam embedding trained-gru edition-results/edition-eval.json edition-results
```

### Fitting the output layer in C++

The [output-layer experiment](../validation/sentence/standalone/README.md#fitting-the-output-layer) starts from the independent source-conditioned GRU. It needs the **private training checkpoint** that produced the Q8. Its correction is specific to that checkpoint. The public pilot and the Ichkil-derived GGUF are different models.

Prepare a training-only GGUF once with the pinned export tools. It has a second output containing a 192-dimensional identity projection after the final normalization. The ordinary reader checks for 15 scores and rejects this training file. Use the same normalized pointed sample format as `fit-solo`. Keep the sample disjoint from the reports you score.

```sh
tool=../../experiments/restore_arabic.sh
reports=../../validation/sentence/standalone
penalty=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["penalty"])' "$reports/output/output-eval.json")
python ../../experiments/output_model.py runtime trained-gru training-only.gguf --probe
bash "$tool" fit-output "$penalty" training-only.gguf < sample.txt > output.bin
python ../../experiments/output_model.py runtime trained-gru updated.gguf --apply output.bin
bash "$tool" --vowel-spelling --final-tanwin --base updated.gguf < reports.txt
```

The C++ fitter learns a correction to the 15 × 192 mark weights and 15 biases. It minimizes summed cross-entropy over scored letters plus half the penalty times the sum of squared corrections. It uses up to 36 L-BFGS iterations with six stored steps and backtracking. It skips words without any marks and includes bare positions in partially pointed words. The 11,584-byte file holds `COH1` and 15 rows of 193 float32 values on the little-endian hosts tested. It contains no checkpoint identifier. Keep its source record and do not mix checkpoints. The exporter folds the result into the original GRU and excludes the training projection. Use new file names for each export.

To combine the update with the native [single-reader profile](#calibrating-one-gguf-in-c), use `fit-solo` on either the original Q8 (frozen) or the new Q8 (refitted) with the same sample. Run `--solo` on the updated Q8 in both cases. Inference still uses one GGUF.

To reproduce the comparisons, use the same build directory, models, reference files and private inputs as [the embedding experiment](#fitting-the-gru-to-a-pointed-sample). The hidden-state cache is training data and must stay private.

```sh
python ../../experiments/test_output.py ./crispnlp-tashkeel
python ../../experiments/cache_output.py runtime ./crispnlp-tashkeel batch pair-cache \
    ilam trained-gru hidden
python ../../experiments/evaluate_output.py runtime ./crispnlp-tashkeel batch pair-cache \
    ilam hidden trained-gru models reference output-results
```

For cross-fitting, pass the same training-only file, sample and penalty to the following commands. Use a new directory. The script calls the C++ fitter once per excluded group and again on the whole sample. It uses only held-out predictions for `fit-solo-cache`. It saves a correction, a profile and the split record. Serving needs just the updated GGUF and the profile.

```sh
python ../../experiments/crossfit_output.py runtime ./crispnlp-tashkeel training-only.gguf \
    sample.txt "$penalty" cross
python ../../experiments/output_model.py runtime trained-gru cross.gguf --apply cross/output.bin
bash "$tool" --solo cross/edition.solo cross.gguf < reports.txt
cp output-results/output-eval.json reference/
python ../../experiments/evaluate_crossfit.py runtime ./crispnlp-tashkeel batch pair-cache \
    ilam hidden trained-gru models reference output-results
```

To reproduce the Ichkil-derived combination, supply the matching first reader, context network and word ranker when fitting and again when decoding. This uses `fit-stack-cache` to fit a separate profile from the three streams of scores. Omit the ranker in both commands for an unranked first reader. Use a fresh directory for each edition.

```sh
python ../../experiments/crossfit_output.py runtime ./crispnlp-tashkeel training-only.gguf \
    sample.txt "$penalty" stacked --base adapted/model.gguf \
    --context results/combined.bin --ranker adapted/full.bin
python ../../experiments/output_model.py runtime trained-gru stacked.gguf --apply stacked/output.bin
bash "$tool" --stack stacked/edition.profile results/combined.bin adapted/full.bin \
    adapted/model.gguf stacked.gguf < reports.txt
```

The [live CLI test](test_crossfit_cli.py) expects a build directory containing the experiment scripts, `runtime/`, the trained checkpoint in `run/`, the three panel text files in `batch/`, `ilam/ilam.txt` and the model paths above. It rebuilds each profile from pointed text, checks both fitted file hashes and compares the live exact-word totals with the saved evaluation. Run it on a hosted CPU worker with the private inputs.

```sh
python test_crossfit_cli.py "$reports/output" cli.json
```

### Fitting the embeddings and output in sequence

Use this offline training path with the private source-conditioned GRU checkpoint. The final reader uses the existing native GGUF decoder. Inference requires neither the training probe nor Python. A model fitted for one edition assumes that edition’s marking conventions. Keep the pointed sample and all training caches private and separate from any scored reports.

The [two-stage recipe](../validation/sentence/standalone/dual/dual-recipe.json) selects the correction independently for the single GGUF and for the GGUF with a refitted profile. These choices may differ. The script checks the checkpoint and training record against the recipe, trains the source and character embeddings, exports a temporary Q8 probe, and fits the last layer on the **updated** hidden values. A penalty of zero in this recipe means to skip the second fit. For any positive penalty the last-layer change is scaled by the selected fraction before export. The profile, when requested, is always fitted from the final GGUF. Each run writes an audit record and requires a fresh destination.

From the same hosted build directory as [the output experiment](#fitting-the-output-layer-in-c), use normalized pointed reports, one per line.

```sh
tool=../../experiments/restore_arabic.sh
recipe=../../validation/sentence/standalone/dual/dual-recipe.json
python ../../experiments/dual_fit.py runtime ./crispnlp-tashkeel trained-gru sample.txt "$recipe" reader --keep-embedding
bash "$tool" --vowel-spelling --final-tanwin --base reader/reader.gguf < reports.txt
python ../../experiments/dual_fit.py runtime ./crispnlp-tashkeel trained-gru sample.txt "$recipe" profiled --profile --reuse reader
bash "$tool" --solo profiled/edition.solo profiled/reader.gguf < reports.txt
```

The optional `--keep-embedding` flag keeps `embedding.pt` in the output directory so another fit can reuse the same first-stage weights. Keep it with the private training files. For inference, copy only `reader.gguf` and the matching `edition.solo` if requested. The `--reuse` option takes the earlier output directory and checks its checkpoint digest, original training identities and normalized sample digest. Omitting both options trains a fresh embedding for each run. Small differences across CPU runs can change the eventual output correction.

For the full [comparison](../validation/sentence/standalone/README.md#fitting-embeddings-before-the-output-layer), use the original `batch`, `pair-cache`, `ilam` and `hidden` directories from the output experiment. The `dual` directory contains private fitted checkpoints and hidden vectors. Publish only aggregate JSON. The fixed comparison needs the archived `embedding/` directory from the earlier embedding fit. It trains on two development works, uses no evaluation labels for fitting and discards its temporary exports. The original shared GGUF supplies the frozen embedding. Comparing a fresh fit against that reference records the maximum score difference, changed top labels and changed lines.

```sh
ref=../../validation/sentence/standalone/embeddings/embeddings.json
python ../../experiments/test_dual_fit.py
python ../../experiments/cache_dual_fit.py runtime ./crispnlp-tashkeel batch pair-cache ilam trained-gru "$ref" dual
python ../../experiments/evaluate_dual_fit.py runtime ./crispnlp-tashkeel batch pair-cache ilam hidden trained-gru dual "$ref" results
python ../../experiments/evaluate_fixed_fit.py runtime ./crispnlp-tashkeel batch pair-cache ilam hidden trained-gru "$ref" embedding results
```

To rebuild the [fixed winner](../validation/sentence/standalone/README.md#one-fixed-gguf-without-a-target-edition-sample), use the original checkpoint, the pinned panel manifest and its calibration file. No scored edition, external profile or hidden-state cache is required. The exporter checks both the correction and GGUF digests before creating the destination. It will refuse a different model or an existing file.

```sh
python ../../experiments/rebuild_fixed_fit.py runtime ./crispnlp-tashkeel batch trained-gru \
    ../../validation/sentence/standalone fixed-reader.gguf
bash "$tool" --vowel-spelling --final-tanwin --base fixed-reader.gguf < reports.txt
```

### Checking confidence before a vowel edit

The optional confidence check considers the two winners from a single beam. One uses the scores before applying the shared mark network, the other uses the complete pattern scores. If they differ, the decoder can reject the edit and return the earlier winner. Both decisions preserve the same bare positions. See the [paired confidence results](../validation/sentence/standalone/README.md#checking-confidence-before-a-vowel-edit).

Run on a CPU worker after the [shared pattern experiments](#shared-letter-patterns-for-rare-readings). The full input directory needs the matching `model.gguf`, `ranker.bin`, `patterns.json`, `pattern-evaluation.json`, `penalties.json` and `evaluation.json` from the preceding experiments. The compact directory needs `model.gguf`, `compact.bin`, `patterns.json` and `compact-patterns.json`.

```sh
bash ../../experiments/standalone.sh --build-only
python ../../experiments/test_edit_gate.py ./crispnlp-tashkeel
cp shared/patterns.json tuned/penalties.json independent-context/evaluation.json independent-patterns/
cp shared/patterns.json tuned/model.gguf compact-patterns/
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python ../../experiments/evaluate_edit_gate.py runtime standalone-spans \
    ./crispnlp-tashkeel independent-patterns full-check
python ../../experiments/evaluate_edit_gate.py runtime standalone-spans \
    ./crispnlp-tashkeel compact-patterns compact-check
```

The optional last argument is the independent score cache. The evaluator writes `gate.json` and `gate.bin` into a new output directory. In `selection`, `selected` is the development winner and `tested` identifies the exported file. If `accept` wins, retain the input ranker. In that case the output file is a diagnostic with a 0.5 logistic cutoff. To reproduce a tested file's output, use `../../experiments/restore_arabic.sh --word-beam full-check/gate.bin independent-patterns/model.gguf` or the matching compact pair. Verify the SHA-256 values under `sha256` and `model` first.

The `CWG1` prefix contains twelve little-endian binary64 coefficients including the intercept adjusted for the threshold. It precedes the existing `CWP1` or `CWM1` file. The decoder accepts nonnegative scores. For verification, `beam-decisions RANKER SCORES` replays cached Q8 scores on the same normalized input. Each output row contains the zero-based earlier, proposed and final reading indices, the decision score and all twelve features. A row with identical winners has zero features. Inference uses only the native executable, its runtime library and the two matching model files.

### Fitting the pattern and context scores together

The [joint fit](../validation/sentence/standalone/README.md#fitting-the-pattern-and-context-scores-together) uses the same full pattern input as the preceding confidence experiment. Include `context.json` from context training alongside the earlier files. It changes the 49 original coefficients, one context strength and two pattern strengths. It preserves the native file layout, candidate set, training counts and both neural networks.

```sh
cp context/context.json independent-patterns/
python ../../experiments/refit_beam_patterns.py runtime standalone-spans \
    ./crispnlp-tashkeel independent-patterns joint-patterns
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh \
    --word-beam joint-patterns/ranker.bin independent-patterns/model.gguf
```

The optional last argument supplies the independent score cache. The evaluator checks the prior coefficients by reconstructing the file byte for byte, then verifies each new decoded line and compares it with original Ichkil. In `refit.json`, `selection.selected` is the development interpolation weight and `selection.tested` is the exported weight. If zero wins, the original ranker remains selected and the evaluator writes the complete joint fit only for diagnosis. Check the GGUF and ranker digests against `model` and `sha256`.

### Single-file Arabic inference

For a compact recurrent GGUF, use the same pinned runtime and build as the larger standalone system. Feed normalized unpointed Arabic reports, one per line. This mode prints one restored line per input and needs no correction tables or Python runtime.

```sh
bash ../../experiments/standalone.sh --build-only
echo 'إنما الأعمال بالنيات' | ./crispnlp-tashkeel --base crisp-tashkeel-selected.gguf
```

To test a second pass on output from an earlier decoder, use `--revise`. This accepts only the canonical marked Arabic produced by this CLI. It changes a label only when both models supply a mark, preserving the first model’s choice of which letters are bare. The fresh network receives stripped Arabic. The second pass never sees reference marks.

```sh
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh ranked | \
    ./crispnlp-tashkeel --revise standalone-spans/standalone-q8_0.gguf
```

The optional context models still use the two-column invocation. When working with a replacement bundle, extract it to an empty directory. Its `pilot.gguf` holds the selected base. Use the supplied calibration for that base, and keep the older rank index in its own directory.

### Comparing recurrent models

Run these steps from the experiment working directory after checking out the runtime. Use a GPU for the full training jobs. The fixed screen produces 2,266,466 marked words. The first job trains a 256-unit network from scratch, then adapts it to 400,941 words from the pilot and related books. The second job imports the original 192-unit Q8 checkpoint, expands its matrix weights and adapts it on those same 400,941 words. Both use a two-layer bidirectional LSTM and give word endings extra loss weight. Save the original pilot separately from any replacement weights.

```sh
bash ../../experiments/standalone.sh --retrained --spans --patterns
d=standalone-spans
python ../../experiments/adapt_recurrent.py runtime "$d"
python ../../experiments/probe_recurrent.py runtime "$d" diacritics/libcrispembed-diacritizer.so
```

The precision check requires both temporary PyTorch checkpoints. It compares PyTorch with the C++ F32 export and then C++ F32 with Q8, using the same padded development windows. It excludes unscored positions when computing absolute errors and decoded counts. The deployed decoder uses overlapping windows and never pads the last report to compute its score. Use its measurements to judge the exported model.

The comparison below also needs the earlier ranked bundle, which includes the word context model. The example uses a separate directory called `ranked` for it. To run on a different CPU host, rerun `standalone_data.py runtime standalone-spans --spans` there and transfer only the two GGUF files and their training reports (`standalone-q8_0.gguf`, `neural.json`, `adapted.gguf`, `adapted.json`). Check the source counts match. No PyTorch checkpoint is needed at this step.

```sh
python ../../experiments/test_recurrent.py runtime diacritics/libcrispembed-diacritizer.so
python ../../experiments/evaluate_recurrent.py runtime standalone-spans ranked selected ./crispnlp-tashkeel
cp selected/pilot.gguf crisp-tashkeel-selected.gguf
echo 'إنما الأعمال بالنيات' | ../../experiments/restore_arabic.sh selected
```

The evaluator selects the most exact complete words on the 86 development reports using the native Q8 decoder. Ties favor the original pilot, then the fresh model. It refits the 30-feature word correction on the same development reports and checks that compact predictions equal the first column of the combined decoder. The [comparison](../validation/sentence/standalone/README.md#recurrent-base-comparison) keeps the earlier word and ranked models separate.

The [source registry](https://github.com/CrispStrobe/CrispFolio/blob/3ff113de0e25ff1dd6245eaef63c903d19d373f7/tool/arabic_vocalized_index.json) gives per-edition credits, upstream URLs and SHA-256 digests. The additional Thaqalayn texts are by al-Kulaynī and al-Ṭūsī, supplied by Stichting Thaqalayn under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The seven Arabic Hadith API collections are credited to Fawaz Ahmed and listed under the Unlicense. The registry notes that the origin of the pointing is undocumented. Preserve these credits and the [pilot credits](https://github.com/CrispStrobe/CrispEmbed/blob/544610f9f9f9fc82b0494baaa5ace335f9ac445e/tools/diacritics/train/arabic_sources.json) including ClArTTS. Processing strips nonalphabetic context, normalizes Arabic letters and groups mark counts by unpointed context. The original passages, count indexes and neural checkpoints are excluded from this repository.
