# Direct Arabic POS supervision from annotated news

The Arabic GGUF supplies a part of speech for a written word and, when available, its literal components. The optional [news classifier](../../src/news_pos.cpp) can propose a different tag on an existing component interval. Its labels come from annotated news. Earlier [name models](../union-names/README.md) instead used membership in entity mentions as evidence. All inference and fitting run in C++. Python prepares references and checks predictions.

## Results on original IAHLT text

The [complete report](news.json) counts correct tags on common byte spans. The development articles set thresholds. Only the five test articles measure transfer within this corpus. No supplied segmentation enters the decoder.

| Articles | Aligned labels | Matching spans | Before | With classifier | Fixed | Lost | Still wrong | Unscored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Development, four | 1,592 | 1,461 | 89.05% | 96.65% | 114 | 3 | 8 | 21 |
| Test, five | 2,407 | 2,213 | 87.53% | **94.71%** | 159 | 0 | 23 | 16 |
| Test with built-in names and contextual PUD tags | 2,407 | 2,213 | 91.14% | 93.58% | 54 | 0 | 12 | 8 |

**Use the news classifier alone for this reference.** It corrected 159 tags on the five test articles. The gains by article were 4, 23, 26, 22 and 84. One article contributed just over half of the total. The decoder matched 91.94% of the aligned test intervals and correctly tagged 2,096 of the 2,213 matches. The [optional boundary model](../news-splits/README.md) addresses the 194 missing intervals in a separate experiment. These accuracies exclude missing intervals. They cannot establish 95% end-to-end accuracy. The [earlier IAHLT written evaluation](../surface-names/README.md) uses space-joined annotated forms and a different denominator.

## Transfer across annotation conventions

The next table uses joint component span and POS F1. Matching the entire interval and tag is required. The final column gives a paired 95% interval for the difference in percentage points, from 2,000 resamples of 397 PUD or 69 PADT document IDs. Every comparison must reproduce the archived baseline and preserve all component intervals.

| Panel | Before | With classifier | Fixed | Lost | Still wrong | Unscored | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PUD, general GGUF | 74.27% | **80.18%** | 1,242 | 31 | 550 | 112 | +5.429 to +6.380 |
| PUD, built-in names and context | 82.08% | **83.13%** | 233 | 19 | 301 | 76 | +0.884 to +1.213 |
| PUD, union, context and learned models | 85.08% | **85.80%** | 167 | 18 | 242 | 36 | +0.587 to +0.867 |
| PADT, general GGUF | 92.80% | **86.94%** | 78 | 1,642 | 104 | 117 | −6.439 to −5.367 |

Built-in names and context means `--resolve-names=per-loc-org --pud-tags=context`. The last PUD row uses the [union of name classifiers](../union-names/README.md), [learned splits](../learned-splits/README.md), [POS selection](../component-pos/README.md) and `--pud-tags=context`. These are development results on previously inspected panels.

* On the general GGUF, 764 PUD X predictions became correct PROPN readings. The same change lost 573 correct PADT tags. **Leave this classifier off for PADT.** Its [separate learned configuration](../component-pos/README.md) reaches 95.36%.
* With the union and learned models, 84 X predictions became correct nouns, 31 became correct verbs and 27 became correct proper names. However, the X to NOUN change left another 98 wrong. VERB to AUX fixed one tag and lost 12. Different conventions for auxiliaries and conjunctions remain important.
* The strongest PUD setting now has 17,624 correct tags on 19,640 matching intervals. At these boundaries, 19,514 correct tags are needed to exceed 95% joint F1. The gap is 1,890. Among the remaining errors, 431 predicted nouns should be proper names.

On [Al-Ansari passages](../passage-pos/README.md), POS accuracy on matching components rose from 79.60% to 80.42% on 6,266 classical intervals (142 fixed, 91 lost) and from 84.38% to 84.69% on 6,471 modern intervals (84 fixed, 64 lost). Another 331 classical and 243 modern changes left the tag wrong. The gains on the IAHLT articles do not extrapolate directly to other genres.

## Data and alignment

The Israeli Association of Human Language Technologies publishes the [Arabic morphology corpus](https://github.com/IAHLT/Arabic-Morphology-IAHLT/tree/2ce98cc1671ceac70e6db0af37068f3ca393e64c) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The source describes annotators reviewing Stanza output. This experiment uses their released comments, spellings and POS labels. It does not run Stanza. The source metadata says `manually_qa-ed = No`, so we do not assume further adjudication. This repository distributes the training code and aggregate statistics. The input text, derived tables and trained parameters stay outside Git.

The [preparation code](../../scripts/check_news_pos.py) checks all three source digests and rejects shared document IDs. It groups multiple annotations by document, paragraph and sentence number. A group must agree on source text and the ordered component spellings. A single annotation can supply a label. If copies disagree on a tag or the label is unsupported, the target is masked.

The classifier receives the original sentence. To find supervision, the script aligns the concatenated component spellings with non-space characters of the source using exact matching blocks. Each retained interval must reproduce its annotated spelling byte for byte. An immediately adjacent ال tagged DET is joined to a following NOUN, ADJ or PROPN target using the latter tag, to match the usual GGUF partition. No missing letter is inserted. Repeated substrings can admit multiple alignments. The reference is a partial projection of IAHLT annotations.

The screen processes test, development and training in that order. Development and training exclude normalized duplicate sentences and sentences with five consecutive words shared with an earlier split, either UD test panel or the Al-Ansari passages. Screening includes the source text of excluded IAHLT groups. The screen applies to this new classifier. The general GGUF has prior exposure to related IAHLT news and the earlier name models use entity supervision. These tests do not establish independence from that earlier training.

## Classifier

The [C++ model](../../src/news_pos.cpp) uses the frozen GGUF's component predictions, written parent POS and dependency relation, exact native entity label, word shape, spelling and adjacent words and tags. Neighbor features stop at sentence boundaries. A 17-class softmax uses 65,536 feature buckets and eight passes of stochastic gradient descent. Predictions during fitting use only native features. Reference tags supply targets. Training excludes native punctuation, symbols and proper names.

After fitting, the trainer rounds each weight to an integer in units of 0.0001. It runs that integer model on the development articles. For each original and proposed tag pair it considers positive differences between the proposed and original class scores, grouping equal values. A cutoff must fix at least three predictions and fix at least twice as many as it breaks. It maximizes fixes minus losses, retaining the larger cutoff on ties. A pair without an accepted cutoff cannot change a tag.

The model and cutoffs are hashed before evaluation. The [runtime](../../src/document.cpp) evaluates all features on the native partition, without cascading changes. Only components whose byte range and tag still agree with native output may change. Earlier name decisions and different split intervals therefore take precedence. Explicit nominal-adverb overrides are applied last. The model does not change underlying native JSON, dependency heads or entity spans.

| Split | Articles | Sentence groups | Inconsistent | Overlap, duplicate or empty | Retained | Aligned labels | PROPN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 32 | 1,092 | 73 | 34 | 985 | 20,875 | 765 |
| Development | 4 | 94 | 3 | 1 | 90 | 1,592 | 34 |
| Test | 5 | 157 | 11 | 0 | 146 | 2,407 | 94 |

After the native span and eligibility checks, 16,823 training examples and 1,267 development examples reached the trainer. The model occupies 2,083,112 bytes. It selected nine transitions. The report lists each integer cutoff and the changes by tag pair.

```text
7431ffb7e1caf37607ba9cb6820d9619ce1f6ed0a8941759f08d9a3427afc508  ar.news-pos
```

## Reproduce

For the exact projection source checksum in news.json use [7d98e15](https://github.com/CrispStrobe/CrispNLP/tree/7d98e15891cb737bf3e0643e4a4a8b3820d40498). [9a7c4bf](https://github.com/CrispStrobe/CrispNLP/tree/9a7c4bfa288d386eaa9633ca6bc3bc5455b18b0e) adds the single-file loader and reproduces the same classifier digest. Use the [build instructions](../../README.md#get-started) and the first shell block in the [Arabic name recipe](../name-net/README.md#reproduce) for the evaluation tools and reference files. Review the [Arabic UD credits](../names/README.md#evaluation-design) and [passage terms](../passage-pos/README.md#reproduce). The classifier alone needs no PADT-trained model and no name model.

```sh
set -eu
revision=2ce98cc1671ceac70e6db0af37068f3ca393e64c
for part in train dev test; do
  file="ar_iahlt-ud-$part.conllu"
  curl -fsSL --retry 5 "https://raw.githubusercontent.com/IAHLT/Arabic-Morphology-IAHLT/$revision/$file" -o "$file"
done
curl -fsSL --retry 6 https://zenodo.org/records/25401656/files/arabic-seg-pos-lemma-eval-corpus-v2.0.zip -o arabic-audit.zip
python3 scripts/check_news_pos.py out/news
build/crispnlp analyze ar --model inputs/ar.gguf --news-pos out/news/ar.news-pos \
  --format components 'كتبت ليلى عن تونس.'
```

For the full union comparison review the [Arabic news research terms](../../data/CORPORA.md#arabic-news-research), then run the following. The script checks the hashes of all three auxiliary models before scoring.

```sh
bash scripts/fetch.sh padt
python3 scripts/check_news_pos.py out/news --extended
build/crispnlp analyze ar --model inputs/ar.gguf --format components \
  --resolve-names --name-model out/news/union.names --pud-tags=context --learned-splits \
  --clitic-model out/local/learned/ar.clitics --component-pos out/local/learned/ar.component-pos \
  --news-pos out/news/ar.news-pos 'كتبت ليلى عن تونس.'
```

To repeat only the C++ fit after preparing the TSV files, use the following command.

```sh
build/crispnlp train-news-pos ar inputs/ar.gguf out/news/train.tsv out/news/dev.tsv > ar.news-pos
```

Each UTF-8 TSV row has three fields, a document ID, a sentence and a space-separated sequence of `start end UPOS` triples. Each interval is half-open and measured in sentence bytes. The trainer rejects shared document IDs, overlapping intervals and boundaries within a UTF-8 character. When preparing different data, screen for overlapping text before fitting.

## Single-file GGUF

The [C++ packer](../../src/news_pack.cpp) takes a general Arabic NLP v3 GGUF and a valid text classifier. It adds a single string field named `crispnlp.ar.news_pos`. The output must be a new file. The original model and its tensor data are unchanged. Keep this derived research model separate from general releases. Any checksum or manifest used for loading must refer to the **packed** file.

```sh
build/crispnlp pack-news-pos ar inputs/ar.gguf out/news/ar.news-pos out/news/ar.news.gguf
build/crispnlp analyze ar --model out/news/ar.news.gguf --news-pos=embedded \
  --format components 'كتبت ليلى عن تونس.'
build/crispnlp analyze ar --model out/news/ar.news.gguf --news-pos=embedded \
  --resolve-names=per-loc-org --pud-tags=context --format components 'كتبت ليلى عن تونس.'
```

The first analysis uses news POS alone. The second adds built-in names and contextual PUD tags, reaching 83.13% PUD joint F1 in one file. The 85.80% setting additionally requires the union, splitter and selector. The packed file alone cannot supply those three models. Omitting `--news-pos=embedded` keeps the standard behavior. Passing both sources is an error.

The [pack report](pack.json) verifies the 45 tensor descriptors, every byte in the original tensor data section including padding, the original metadata values and the embedded classifier. The only changes are the extra field, metadata count and associated offsets and padding. File size grew from 12,970,528 to 15,053,696 bytes. Native JSON, default components, news components and news with built-in names and context all matched the separate-file CLI byte for byte on 146 IAHLT and 1,000 PUD sentences. The checker also rejects a missing embedded classifier, duplicate sources, malformed input, nested packing and reuse of an existing output.

```text
01eabce952f00e3df1c7a63bde5b5612b445f5d6b3ac6879b1678024547a8e5d  ar.news.gguf
```

After the input preparation above, [rebuild and verify](../../scripts/check_news_pack.py) the single-file export in a fresh directory.

```sh
python3 scripts/check_news_pack.py out/single
cmp out/single/pack.json validation/news-pos/pack.json
```
