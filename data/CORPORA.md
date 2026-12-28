# Optional corpus models

The files listed below are derived from the indicated corpora. Each
download includes a source revision, credits and SHA-256 checksums. The
CrispNLP contributors filtered training overlaps, projected annotations
and fitted new tag, lemma and morphology parameters in C++. The UD archive also
includes contextual morphology, joint reading models and reading selection weights. Keep these
credits, changes and license links when redistributing the layers.
[Input revisions and digests](https://github.com/CrispStrobe/CrispNLP/blob/main/data/corpora.tsv)
pin the exact source files. No upstream endorsement is implied.

## Latin and Persian

The `latin-persian-ud-cc-by-sa-4` archive contains the following derivatives
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

- `la_llct.*` uses [UD Latin LLCT](https://github.com/UniversalDependencies/UD_Latin-LLCT/tree/df63d06c5a7788b457f50bf37526146e9225c27d), the Late Latin Charter Treebank by Timo Korkiakangas, Flavio Massimiliano Cecchini and Marco Passarotti. It covers early medieval legal documents written in Tuscany from 774 to 897.
- `fa_seraji.*` uses [UD Persian Seraji](https://github.com/UniversalDependencies/UD_Persian-Seraji/tree/f993cdd1189448b71f6dfa4fa537618ea46df10a), based on the Uppsala Persian Dependency Treebank. Contributors include Mojgan Seraji, Filip Ginter, Joakim Nivre, Martin Popel, Daniel Zeman and Minoo Nassajian. See Seraji, Ginter and Nivre (2016), *Universal Dependencies for Persian*.
- `fa_perdt.*` uses [UD Persian PerDT](https://github.com/UniversalDependencies/UD_Persian-PerDT/tree/18153f51de8f0ee44c81c930d2c5e678ae82db44) by Mohammad Sadegh Rasooli, Pegah Safari, Amirsaeid Moloodi and Alireza Nourian.

## Modern Standard Arabic inflections

The `arabic-unimorph-cc-by-sa-3` archive contains `ar_ara.*` under
[CC BY-SA 3.0 Unported](https://creativecommons.org/licenses/by-sa/3.0/).
Credit the [UniMorph project](https://github.com/unimorph/ara/tree/e9b7521ab75e3a7da6f996a428031164993e6f19)
and [English Wiktionary contributors](https://en.wiktionary.org/).
Only the original `ara` table is used. It supplies isolated inflections,
without sentence context. The adapter maps UniMorph categories to a
subset of UD-style fields. The downloadable tagger predicts only noun,
adjective and verb classes. **Use it only for isolated paradigm forms.**

## Separate local Arabic evaluation

No download includes QuranMorph or any parameters trained on it.
Diyam Akra, Tymaa Hammouda and Mustafa Jarrar (2025),
[QuranMorph, Morphologically Annotated Quranic Corpus](https://arxiv.org/abs/2506.18148),
SinaLab, Birzeit University. The
[mirror](https://github.com/taziksh/quran-frequencies/tree/079cdc74cd494ec1b35011363288d80cae047c51/data/quranmorph)
includes a [license document](https://github.com/taziksh/quran-frequencies/blob/079cdc74cd494ec1b35011363288d80cae047c51/data/quranmorph/license.docx)
that names CC BY 4.0, links to CC BY-ND 4.0 and adds use and citation
conditions. Review those terms before running this optional experiment.
The workflow never fetches these files.
