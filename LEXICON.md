# Offline lexical service (AR-LEX)

CrispNLP's independent C++17 lexical library and CLI are separate from neural
document prediction. They are usable without a GGUF, CrispEmbed checkout,
network access or a Python runtime. Python is only an optional build-time
converter.

```sh
cmake -S . -B build-lex -DCRISPNLP_LEXICON_ONLY=ON
cmake --build build-lex
ctest --test-dir build-lex --output-on-failure
curl -fL 'https://raw.githubusercontent.com/CAMeL-Lab/ArabicChainBank/d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5/chainbank/chainbank_v1.3.csv' -o chainbank.csv
python3 scripts/import-lexicon.py chainbank chainbank.csv chainbank.lex
build-lex/crispnlp-lexicon ar root غفر chainbank.lex
build-lex/crispnlp-lexicon ar lemma استغفر chainbank.lex
```

The converter checks the exact pinned source digest and never downloads
automatically. ChainBank entries preserve source POS, Arabic headword, root,
pattern, derivational class, and a source row reference. Both directions of
reported derivation edges are available; glosses are **unreviewed**, not
historical dictionary definitions. A verbal noun is a derivational target,
not a conjugated form. Unknown root placeholders are not indexed as roots.
For a root family, search the unseparated Arabic radicals (e.g. غفر).

This is not yet a full conjugation engine. A pack may provide explicitly
attested or generated inflections; the lookup service returns these without
guessing. Native Camel Morph generation and a consumer bridge are separate
lanes. Corpus examples must be from cleared editions, not generated text.

Native API: `include/crispnlp/lexicon.h`. Exact matches precede folded matches;
both are returned unless `--exact` is set. Folding for Arabic removes vowel and
selected Qurʾanic marks and folds wasla to alif; it does not collapse hamza
seats, alif maqsura and ya, or ta marbuta and ha. For other languages this
version uses exact UTF-8 comparison; NFC and language-specific policies are
future work. The original form is preserved in each record. Ambiguity is
not resolved by lookup order.

## Pack format: CRISP-LEXICON v1

UTF-8, tab separated, one record per line, LF or CRLF; no escaping or
embedded tabs/newlines. A source may be loaded once per index. Entry IDs
are source-local. The first two records are mandatory.

| Record | Subsequent columns |
| --- | --- |
| CRISP-LEXICON | 1 |
| source | id, language, licence, source URL, revision, source SHA-256, attribution, licence evidence URL |
| entry | id, lemma, root (optional), POS, pattern (optional), reference |
| form | entry id, kind, surface, features, evidence, reference |
| definition | entry id, language, text, evidence, reference |
| relation | entry id, kind, target entry id, reference |
| example | entry id, source sentence, reference, translation (optional), translation language (optional) |

An entry must precede its dependent records; relation targets may follow
the relation. They must exist before load completes. The evidence enum is
`attested`, `reviewed`, `generated`, `predicted`, or `unreviewed`. Examples have
source references and must be actual supplied sentences; if a translation
has separate rights or provenance, split it into a separately cleared pack
rather than rely on this v1 record. Do not mix assets with different
licences in a source. The policy allowlist denies unknown/ND licences and
requires explicit `--tier-b` for SA/NC/GPL. A source declaration is not
authentication; an app must verify the pack's own digest against an
externally trusted manifest and retain its full original notices and
attribution. Source SHA-256 is the input digest, not a pack signature.

## Validation

2026-12-28 host Linux: direct C++17 build with GCC `-Wall -Wextra -Wpedantic
-Werror`; lexical fixture tests passed (including malformed UTF-8, dangling
relations, duplicate entries and sources, excluded licences, SA opt-in,
Arabic wasla/hamza/weak forms, exact/folded homographs, Greek isolation and
unknown queries). Source CSV SHA-256
`bcf3a4f15f7ea5edba24ade243196ecd04dd3b80afaadaaf80464571e6e38e7c`,
39,531 source rows converted into 38,883 distinct records (including
parent-only nodes) and 63,026 directed relation records including their
source-row evidence. Root غفر returned 19 entries, including استغفار as
the source's ٱِسْتِغْفَار and a typed verbal-noun edge from form X.
The generated pack checksum is
`638f95c8f343deb93886cf5af496369a19c438c617e612530c46d0e8a93b99b3`.
These are structural/smoke tests, not independent linguistic accuracy claims.

One cold CLI process (loading the 16 MB text pack, then one query) took
1.80 s and about 94 MiB peak RSS on this host. A persistent index avoids
reloading per word; a portable mapped/indexed pack remains important for
mobile memory use.

## Combined Arabic dictionary (ABI 4)

The native bridge `include/crispnlp/arabic_dictionary.h` and
`crispnlp-arabic-dictionary` combine all analyzer readings, source-scoped
written-form/lemma matches and root-family matches, plus generated active
third-person singular masculine perfect/imperfect indicative and second-person
singular masculine imperative, or plural candidates for nouns/adjectives.
Generated analyses remain separate from lexical definitions and derivational
relations: a root match is not a confirmed sense, and an empty category does
not justify guessing a form. No context ranker or backoff is enabled.

Use a [verified ABI 4 checkout](https://github.com/CrispStrobe/CrispEmbed/tree/fac4dc9461d4b44a95ab821d2715f4c689dde5ea)
with the standalone morphology sources, independently of the document-model
runtime pin. For a self-contained executable link the standalone static library:

```sh
cmake -S . -B build-lex -DCRISPNLP_LEXICON_ONLY=ON \
  -DCRISPNLP_AR_MORPH_SOURCE=/path/to/CrispEmbed -DCRISPEMBED_AR_MORPH_STATIC=ON
cmake --build build-lex --target crispnlp-arabic-dictionary
build-lex/crispnlp-arabic-dictionary --db proofing.cmorph \
  fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909 \
  استغفر chainbank.lex
```

Prefer `--manifest PATH SHA256` for distribution, because it verifies the
bundle notices as well as the database. `--db` is for an externally trusted
bare artifact; callers must retain its separate license and provenance.
The CLI accepts only Tier A lexical packs, whose digests must likewise be
verified by the caller before invoking it. JSON preserves every analysis,
exact lexeme/POS groups, raw generated features and source evidence. No
source-specific definitions are attached to a morphological candidate by
an unverified identity mapping.

Direct GCC C++17 strict-warning build and offline `tests/arabic_dictionary.py`
passed with the released proofing DB and pinned ChainBank pack: استغفر
returned 33 analyses across three candidate lexemes and 19 root-family
entries, with اِسْتَغْفَرَ, يَسْتَغْفِرُ, اِسْتَغْفِرْ and a typed
verbal-noun edge to ٱِسْتِغْفَار. قال returned the expected قُلْ and يَقُولُ;
unknown input had no candidates or lexical matches. No independent accuracy
claim. The full document-runtime build and CMake configuration were not
executed in this environment (no CMake installed). Mobile/native release,
full paradigm UI, reinflection and memory optimization remain open.

## Arabic WordNet 4.1 (optional modern lexical source)

The pinned `scripts/import-arabic-wordnet.py` converter takes the compressed
WN-LMF input at [v4.1.0 commit 3d244b3](https://github.com/Salah-Sal/arabic-wordnet-v4/tree/3d244b30a0e4a8807bc7509cac32342ad5a4e86d).
It requires the exact input digest and the complete notice set under
`data/lexicon-notices/arabic-wordnet-v4.1/`. The official Princeton WordNet
3.0 terms replace the missing upstream notice file; the OEWN 2024-edition
notice also references WordNet 3.1 and is preserved independently.

```sh
python3 scripts/import-arabic-wordnet.py awn4.xml.gz awn4.lex
build-lex/crispnlp-lexicon ar lemma عقل awn4.lex
```

Keep `awn4.lex.notices/` with the pack. The converter preserves 184,238
individual sense IDs and 120,630 synset/ILI references. The 297,150 original
synset edges connect deterministic representative senses; 127,216 internal
member links connect all remaining senses to their representatives in both
directions, for 424,366 total relation records. It does not infer etymological
roots, merge homographs, or import 35,483 translated examples as corpus
attestations. Definitions are explicitly unreviewed AI-assisted translations.
This roughly 103 MiB text pack is a desktop/development asset, not a
mobile-ready default. Independent review, binary compaction and Folio/HF
integration remain open. No new source bytes are vendored into Git.

Real release conversion passed on Linux; pack SHA-256
`57c9c63ea717ffa04270fa8289d673e7452bb5eb0731442132a34f3db23f8c2c`.
The native loader accepted the identical lexical record stream and returned
seven distinct sense entries for عقل, all definitions unreviewed, no inferred
roots or corpus examples. The final source header adds the second Princeton
copyright notice, and the final converter verifies the five original notice
file hashes before conversion. This checks structural integrity, not meaning.
