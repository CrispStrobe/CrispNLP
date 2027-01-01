# Arabic time and place expressions

The [name audit](../names/README.md) found 498 exact WikiNews noun spans where the general Q8 emitted ADP. The native entity labels gave no support for a person or place on any of them.

Some Arabic expressions can be analyzed by their function as adpositions or by their nominal form in a construct. For example, قبل in قبل الفجر can mean “before” and take a genitive complement. The [Arabic grammar discussion of time and place](https://adamiturabi.github.io/arabic-tutorial-book/content/dharf.html) describes adverbial functions of nouns. The [Arabic PADT inventory](https://universaldependencies.org/treebanks/ar_padt/index.html) lists several such forms as ADP. The [Farasa tag inventory](https://people.csail.mit.edu/jrg/2017/QCRI-IPM-2017.pdf#page=12) uses a separate preposition class.

## Results on 1 January 2027

**Choose the convention of your reference.** WikiNews scores all 79 changed occurrences of مع as NOUN. PADT scores all 98 changed occurrences as ADP and PUD scores all 85 as ADP. The [counts by spelling](nominals.json) show similar differences for بين, خلال and قبل.

| Panel | Changed | Fixed | Lost | Span and tag F1 before | With nominal reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| WikiNews | 429 | 427 | 0 | 81.03% | 82.82% |
| NoorGhateh | 4 | 4 | 0 | 83.92% | 84.87% |
| Arabic PUD | 444 | 2 | 424 | 74.27% | 72.21% |
| Arabic PADT | 544 | 14 | 526 | 92.80% | 90.88% |

For WikiNews and NoorGhateh both runs enable article splitting and unknown name resolution. The UD comparisons use native components as the baseline. Only the nominal option changes within each pair. The scorer requires each baseline to reproduce the [earlier count and score fields](../names/names.json) exactly. Boundary F1 stays fixed in every comparison.

A fix is a component that newly matches both the exact span and the reference tag. A loss is a formerly correct match. Changes also include previously incorrect tags that remain wrong and components without an aligned reference. Two WikiNews occurrences of حول have a verb reference and stay wrong. The 427 corrections remove 85.74% of the original 498 disagreements and raise the number of fully correct WikiNews words from 12,750 to 13,177 out of 16,480. The four NoorGhateh fixes use only the coarse nominal versus particle distinction.

## What the option does

The [C++ rule](../../src/document.cpp) matches a fixed list of 30 Arabic spellings only when the model emits ADP on an entire component. It ignores marks, elongation and the distinction between alif and alif waṣla for matching. It changes the output tag to NOUN and preserves the exact text, parent and byte range. The list includes both independent forms and stems that can take a suffix. The rule cannot distinguish every reading of a homograph.

The motivating count was known before this experiment. No evaluation file supplied training rows or thresholds. This measures a different output convention on previously inspected panels. It does not show that the underlying tagger learned new grammar.

## Reproduce

Follow the [build and model instructions](../../README.md#get-started) in a fresh checkout of [5ce67e8](https://github.com/CrispStrobe/CrispNLP/tree/5ce67e8eedce8794d51969bb70907fc5b83aafa1). The receipt includes a checksum of the C++ source at that revision. Use Python 3.10+ with gguf 0.17.1, PyTorch, NumPy, SciPy and requests for scoring. See [the four reference sources and credits](../names/README.md#evaluation-design) for the original terms, projections and overlap limitations.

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
curl -fsSL --retry 3 https://raw.githubusercontent.com/kdarwish/Farasa/d1fa27050cee4af81b47b6f39ac671cefb22e049/WikiNews.pos.ref -o WikiNews.pos.ref
curl -fsSL --retry 2 https://zenodo.org/api/records/18138582/files/NoorGhateh_wordsxml.xml/content -o noor.xml || curl -fsSL --retry 2 'https://zenodo.org/records/18138582/files/NoorGhateh_wordsxml.xml?download=1' -o noor.xml

for corpus in ar_pud padt; do
  python3 evaluation/tools/nlp/fetch_ud.py "$corpus" data
done
python3 scripts/check_nominals.py nominals.json
cmp nominals.json validation/nominals/nominals.json
```
