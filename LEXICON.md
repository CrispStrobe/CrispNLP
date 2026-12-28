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

## CRLEX2 file-backed binary packs

The validated text interchange remains CRISP-LEXICON v1; CRLEX2 is a
lossless, deterministic binary representation of one source. It interns
identical strings and stores sorted indexes for exact and conservative folded
form/lemma/root queries. The cross-platform C++ reader reads only queried
index pages, strings and entries from an immutable file; no database library
or unbounded cache. Text and binary packs can be mixed in `LexiconCollection`
and use the same `LexicalReader` interface, including the ABI 4 Arabic service.
Source IDs cannot be duplicated. Tier A is the default for either format.

```sh
crispnlp-lexicon --compact chainbank.lex chainbank.clx
crispnlp-lexicon ar root غفر chainbank.clx
crispnlp-arabic-dictionary --db proofing.cmorph SHA256 استغفر chainbank.clx
```

A host must verify the compact file's externally trusted SHA-256 and retain
all source notices before use. The reader bounds and checks the header,
source, directory ranges, entry counts, queried UTF-8 strings and posting
extents; lazy access is not a full-file verification or a substitute for the
trusted digest. The file must remain immutable for the lifetime of the reader.
Mobile signing, device measurements, distribution and UI remain separate.

### Binary wire contract (version 2)

All integer fields are unsigned little-endian. Strings are UTF-8, no NUL
terminator. String and entry IDs are zero-based, each source local. Header:

| Offset | Field |
| --- | --- |
| 0 | 8-byte magic `CRLEX2\\r\\n` |
| 8 | u32 version 2; u32 header length 160 |
| 16 | u64 complete file byte length |
| 24 | u64 string count; u64 entry count |
| 40 | u64 string-directory offset; u64 entry-directory offset; u64 source-offset |
| 64 | six pairs `(u64 index-directory offset, u64 key count)`, exact form/lemma/root then folded form/lemma/root |

The canonical sections are source (eight u32 string IDs, source id, language,
licence, URL, revision, input SHA-256, attribution, licence URL), string
directory (`count+1` absolute u64 offsets), entry directory (16 bytes per row:
u32 ID string, u32 record byte length, u64 absolute offset), then six index
directories (16 bytes per row: u32 key string, u32 posting count, u64 absolute
offset). The string directory points to concatenated sorted string bytes; its
last offset is the end of strings. The entry and key directories are sorted by
UTF-8 byte order. Entries follow the strings, then postings. A posting is a
strictly increasing array of u32 entry ordinals. Entry records begin with four
u32 counts (forms, definitions, relations, examples), then six u32 IDs (entry
ID, lemma, root, POS, pattern, reference), then arrays of u32 string IDs in the
original text field order, excluding record kind and entry ID: form 5,
definition 4, relation 3, example 4. This preserves order, sense IDs, evidence,
translation strings and all directed relationships. Exact matches precede
folded matches; duplicates are removed by source/entry identity. Arabic folding
is defined by `lexical_fold`, not a broad script normalization.

### Real-data validation (2026-12-28)

Direct GCC C++17 strict warnings build and existing lexical fixture suite
passed, including binary/text equality, Tier B opt-in, duplicate sources,
truncated headers and bad postings. `tests/lexicon_compact_real.cpp` compared
full JSON for deterministic sampled queries, each in exact and folded mode:
ChainBank **366/366** (2,098 returned records), WordNet **300/300** (647 returned
records). The combined Arabic dictionary integration tests also passed with
compact ChainBank. Conversion is deterministic; original notice files remain
necessary, especially WordNet's dual Princeton/OEWN notices.

| Source | Text bytes | Compact bytes | Compact SHA-256 |
| --- | ---: | ---: | --- |
| ChainBank | 16243512 | 11431578 | `081ac156a6a75f924384b8ab18acfe0ab773bb4cfcd5b331fe3e0904071a7018` |
| WordNet 4.1 | 107582381 | 85847961 | `aa980ebb005636c19c03fc5d4a814744e925ee1c90383381acc688f8ad8e11f1` |

Linux x64 single process, OS cache warm, wall time includes launch and output;
ChainBank root غفر: text 1.318 s/96896 KiB RSS, compact 0.0148 s/8064 KiB;
WordNet lemma عقل: text 12.7046 s/426240 KiB, compact 0.0384 s/8064 KiB.
These are host smoke measurements, not physical-device latency or linguistically
independent accuracy. File-backed random access is preferable to a whole-file
heap copy; a browser adapter must explicitly manage its own storage strategy.

## Explicit maṣdar candidates

The ABI-4 combined Arabic dictionary now returns `masdarCandidates` on verb candidates only. These are separate from `generated` principal forms. It accepts known ChainBank v1.3 verbal-noun, mīm-maṣdar and other nominal maṣdar class edges from exact vocalized verb parents with a matching analyzer root; targets must be nouns of that same root. It does not accept a generic root-family member, instrument, place, participle, artificial abstract noun or unrelated homograph. Each edge preserves the exact class (`relation`), parent/target entry IDs, source row reference, revision, licence and `evidence: unreviewed-derivation`. An empty list means no matching evidence, not that the verb has no maṣdar. Some `n_verb_i` and `masdar_m` nouns are lexicalized objects or senses: present only as candidates, never canonical/independently attested maṣdars.

Offline test against the pinned ChainBank CSV and verified Camel Morph proofing DB: 24 selected words (strong, weak, derived, geminate, homographic, quadriliteral, out-of-vocabulary), 56 verb candidates, 40 nonempty, 105 direct source edges. `tests/arabic_masdar.py` compares each candidate with the source rows and the entire combined output on text and compact packs. All passed, plus the original combined dictionary integration. The 16 empty candidates remain abstentions. No representative accuracy claim or human-reviewed classical validation. Example: exact `ٱِسْتَغْفَر` can list `ٱِسْتِغْفَار`; `كَتَب` can list `كِتَابَة`, not `مَكْتَب` or `كَاتِب`.

## Portable Arabic principal forms

The optional CC BY 4.0 table belongs exclusively to Arabic ChainBank 1.3.
Reproduce it with Python 3.11 or later, the [CrispEmbed ABI 4 library](https://github.com/CrispStrobe/CrispEmbed/tree/fac4dc9461d4b44a95ab821d2715f4c689dde5ea/tools/arabic_morph),
the [proofing database](https://huggingface.co/cstr/camel-morph-msa-v1.0/tree/d5364e04af7a40b0c9044ed127606e585be15272/proofing-bin)
and [ChainBank CSV](https://github.com/CAMeL-Lab/ArabicChainBank/blob/d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5/chainbank/chainbank_v1.3.csv).

```sh
python3 scripts/import-lexicon.py chainbank chainbank_v1.3.csv chainbank.lex
python3 scripts/export_arabic_principal.py "$LIBRARY" "$DATABASE" chainbank.lex forms.tsv
python3 tests/arabic_principal.py "$LIBRARY" "$DATABASE" chainbank.lex forms.tsv --all
```

The TSV columns are `id`, `lemma`, `past`, `present`, `imperative` and `plural`.
Split alternatives at `|`. Empty fields indicate missing evidence. Always distribute the
[attribution and both upstream notices](https://huggingface.co/datasets/cstr/crispfolio-sources/tree/f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3)
with the table and keep the original ChainBank credit. The SHA-256 is
`f62134833d4f7638b5e6e453c88d8f73920613fab8c09c1bb86c6e9ed8ed90bd`.

The export keeps uncliticized lexical readings with the same vocalized lemma,
root and part of speech. It omits unglossed entries and retains alternatives
when senses share a key. Of 38,883 entries, 28,230 have generated results.
9,010 of 11,320 verbs have past and present in the third person masculine
singular and the second person masculine singular imperative. Plurals are
indefinite nominatives for 12,880 nouns and 6,331 adjectives. The separate
maṣdar rules use direct derivations. Round trips measure generator consistency.
They do not measure sense-level accuracy.
