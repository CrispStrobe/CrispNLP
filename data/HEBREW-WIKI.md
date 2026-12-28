# Hebrew Wiki derivatives

The files `he.words`, `he.clitics`, `he.paradigm`, `he.joint`, `he.ctx`, `he-all.lemma`, `he-all.pos` and `he.extended.morph` are distributed under
[Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/).

- [Hebrew IAHLTwiki](https://github.com/IAHLT/UD_Hebrew-IAHLTwiki/tree/57af434f22bf88f4e75ccaa43bc1426952ac2fa0),
  the Israeli Association of Human Language Technologies, the treebank
  contributors and Hebrew Wikipedia contributors.
  [Source terms](https://github.com/IAHLT/UD_Hebrew-IAHLTwiki/blob/57af434f22bf88f4e75ccaa43bc1426952ac2fa0/LICENSE.txt).
- [Hebrew IAHLT Knesset](https://github.com/IAHLT/UD_Hebrew-IAHLTKnesset/tree/604cb05eacc95e2fc83a5b7b888815f22953b829),
  IAHLT and contributors, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

CrispNLP screens overlapping training passages, selects individual words
and fits a form lexicon, edits, POS weights, contextual feature weights, a joint reading model and lemma-conditioned morphology.
The clitic model also learns how to expand printed tokens and decode word readings from the component annotations.
The word model fits a tagger, lemma ranker and agreement model to those same word sequences.
See TRAINING.md for the recipe. Preserve attribution, identify further
changes and use the same license for shared adaptations.
