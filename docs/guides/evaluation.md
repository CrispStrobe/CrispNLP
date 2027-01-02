# Development results and their interpretation

[Project overview](../../README.md) · [Guide index](README.md)

**Experimental.** All five languages have a GGUF for tokenization, contextual
POS and coarse syntax. Entity supervision varies by checkpoint. All five languages
have optional corpus models. The [Latin, Persian and Arabic comparison](../../validation/corpora/README.md)
shows why the corpus matters. On Latin charters, POS reached 99.32%
and lemmas 98.32%. Getting POS, lemma and features right together reached
91.44% with the original split model and 93.52% with the
[optional contextual model](../../validation/context/README.md). The
[joint decoder](../../validation/joint/README.md) brings this to 93.65%
with exact feature accuracy of 95.04%. All are development results. The public
Arabic inflection model covers isolated paradigms. The separate
[Arabic news experiment](../../validation/padt/README.md) reaches 83.20% on
complete surface readings with a vocalized lemma ranker. See
[training and credits](../../TRAINING.md) before using any data.

[Development results](../../validation/README.md) include exact entity spans
for Arabic, Hebrew and Persian, and lemma and feature accuracy for Greek
and Hebrew. [Runtime compatibility](../../RUNTIME.md) covers the GGUF decoder.

The [native fallback results](../../validation/lemma/README.md) include 97.33%
explicit lemma accuracy on Koine Greek with CrispFolio and 95.37% on
Hebrew Knesset with expanded training data. Hebrew Wiki reached 92.19%
with expanded morphology. These are development results.

[Progress toward 95%](../../validation/accuracy/README.md) measures explicit
lemmas, complete grammatical readings and the effect of using Stanza
as an offline reference. [Next experiments](../../PLAN.md) cover all five
languages.
