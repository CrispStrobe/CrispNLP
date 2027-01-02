# Specialist Arabic and Hebrew readings

[Project overview](../../README.md) · [Guide index](README.md)

## Qurʾanic Arabic

Download `ar_v3_tafsir-mixed.gguf` from the [Tafsir Arabic model card](https://huggingface.co/cstr/CrispNLP-GGUF/tree/main/arabic-tafsir) into `inputs/`. Check the file against the published SHA-256, then pass it to the Arabic analyzer.

```sh
build/crispnlp analyze ar --model inputs/ar_v3_tafsir-mixed.gguf 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

The [evaluation](https://github.com/CrispStrobe/CrispEmbed/tree/crispnlp-v3-tafsir/docs/validation/nlp/arabic-tafsir) measures coarse stem agreement on supplied words from reserved surahs. For modern Arabic, use the general Arabic model. [Try Qurʾanic Arabic in the browser](https://crispstrobe.github.io/CrispEmbed/nlp/#ar-tafsir).

The optional contextual encoder scored 87.79% coarse agreement on the same pointed targets. Download the GGUF and its SHA-256 file from the [contextual model release](https://github.com/CrispStrobe/CrispEmbed/releases/tag/crispnlp-v3-tafsir-encoder) into `inputs/`.

```sh
(cd inputs && shasum -a 256 -c SHA256SUMS)
build/crispnlp analyze ar --model inputs/ar_v3_tafsir-encoder-mixed.gguf --format native 'إِذَا جَآءَ نَصْرُ ٱللَّهِ وَٱلْفَتْحُ'
```

The [benchmark report](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-v3-tafsir-encoder/docs/validation/nlp/tafsir-encoder/README.md) defines the coarse categories and records the second training seed. The release includes the [offline sentence explorer](https://github.com/CrispStrobe/CrispEmbed/releases/download/crispnlp-v3-tafsir-encoder/CrispNLP-offline-tafsir-encoder.zip).

## Expand Arabic and Hebrew clitics

One printed token can represent several grammatical words. An optional
C++ model predicts their ordered forms, POS tags, lemmas and features.
For example, Arabic `للبيت` can expand to `ل` and `البيت`. Restored
letters have no individual offsets in the original text.

For modern Hebrew, unpack the `hebrew-wiki-cc-by-sa` archive into
`wiki` and use the matching base GGUF.

```sh
build/crispnlp analyze he --model inputs/he.gguf --clitic-model wiki/he.clitics \
  --format expanded 'הוועדה התכנסה בבית.'
```

For Arabic news, follow the [separate PADT training recipe](../../TRAINING.md#arabic-and-hebrew-clitics)
before running this example. The public archives exclude its parameters.

```sh
build/crispnlp analyze ar --model inputs/ar.gguf --clitic-model out/local/ar.clitics \
  'وكتب رسالة للبيت.' | jq '.words'
```

Set `Config::clitic_model` in C++. The vector `doc.words[i]` holds
one or more analyses for printed token `i`. JSON exposes a flat
`words` array with zero-based `token` indices into `native.tokens`.
Use the parent for original start and end bytes. Surface readings,
entities, chunks and dependency indices keep their original meaning.

`--format expanded` emits CoNLL-U with multiword ranges, continuous
word IDs within each sentence and offsets on printed tokens only.
Word-level dependency columns are blank (`_`) because the parser
predicts surface heads. Use `--format conllu` for the original surface
analysis. Omit the model or set `CRISPNLP_CLITICS=0` to disable it.
See the [segmentation and reading results](../../validation/clitics/README.md).

## General Hebrew with vowel points

The pinned runtime uses bare Hebrew spelling internally and preserves the original marks and UTF-8 token ranges in native JSON. Build with the current runtime pin and analyze pointed text with the standard Hebrew model. [Benchmark and controls](https://github.com/CrispStrobe/CrispEmbed/blob/main/docs/validation/nlp/hebrew-clitics/README.md#pointed-input-in-general-hebrew)

```sh
build/crispnlp analyze he --model inputs/he.gguf --format native 'הַשַּׁעַר הָרִאשׁוֹן בְּבֵאוּר הַתְּשׁוּבָה'
```

## Biblical Hebrew

Fetch the 31-book model and pass it to the Hebrew analyzer. The pinned runtime preserves vowel points, cantillation and byte offsets in the output. It skips cantillation in POS inference and recognizes standalone Hebrew verse separators.

```sh
scripts/fetch.sh he-biblical-library
build/crispnlp analyze he --model inputs/he-biblical-library.gguf --format native 'וַיְהִ֗י ׀ דְבַר־יְהוָה֙ אֶל־יוֹנָ֣ה׃'
```

The released Q8 file reaches 92.61% on pointed and 91.00% on unpointed words from five held-out books. The evaluation covers eight projected stem classes with supplied word boundaries. [Training, corpus credits and evaluation](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew/docs/validation/nlp/hebrew-library/README.md) · [Browser example](https://crispstrobe.github.io/CrispEmbed/nlp/#he-biblical-library)


The optional dictionary-assisted model adds STEPBible headwords and raises pointed agreement to 93.69% on the five-book panel. It uses the same Q8 neural tensors as the 31-book model.

```sh
scripts/fetch.sh he-biblical-library-names
build/crispnlp analyze he --model inputs/he-biblical-library-names.gguf --format native 'וַיֹּאמֶר לִמְהוּמָן בִּזְּתָא חַרְבוֹנָא בִּגְתָא וַאֲבַגְתָא'
```

[Dictionary credits and benchmark](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-names/docs/validation/nlp/hebrew-names/README.md)


The expanded Biblical Hebrew model adds supervision for particles, participles and other morphology. On the same 12,037 pointed words from five held-out books, the expanded POS score rises from 80.12% to 93.68%.

```sh
scripts/fetch.sh he-biblical-expanded
build/crispnlp analyze he --model inputs/he-biblical-expanded.gguf --format native 'וְלֹא שָׁמַע אֶל דְּבַר יְהוָה'
```

[Training, benchmark and credits](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-expanded/docs/validation/nlp/hebrew-expanded/README.md)


The Biblical Hebrew clitic model assigns parts of speech to literal segments of written words. The native JSON adds `segment_pos` alongside `segments` for split words. The offsets for the written word are half-open UTF-8 bytes. The segment strings join to the source spelling, including cantillation.

```sh
scripts/fetch.sh he-biblical-clitics
build/crispnlp analyze he --model inputs/he-biblical-clitics.gguf --format native 'וַיְהִ֗י וְלֹא שָׁמַע אֶל דְּבַר יְהוָה'
```

[Training, benchmark and credits](https://github.com/CrispStrobe/CrispEmbed/blob/crispnlp-wasm-v3-hebrew-clitics/docs/validation/nlp/hebrew-clitics/README.md)
