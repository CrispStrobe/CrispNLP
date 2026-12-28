#!/usr/bin/env python3
"""Offline, deterministic principal forms for the pinned Arabic ChainBank pack.

Run under Python 3.11+ with positional arguments LIBRARY DATABASE chainbank.lex
forms.tsv. Alternative forms are pipe-separated within each TSV field. Keys
consist of the vocalized headword, root and part of speech. Multiple source
IDs can share this key, so all values are candidates for the headword.

Build the shared crispembed-ar-morph library from CrispEmbed commit
fac4dc9461d4b44a95ab821d2715f4c689dde5ea (standalone tools/arabic_morph).
Use the verified Camel Morph proofing-bin release and import-lexicon.py
chainbank output. Before distribution include both CC BY 4.0 sources' full
attribution, LICENSE/NOTICE, immutable revisions and a statement of changes.
This build-time utility does not download data or authorise distribution.
"""

import argparse
import collections
import ctypes
import functools
import hashlib
import json
import os
from pathlib import Path
import tempfile

CHAINBANK_SHA256 = "638f95c8f343deb93886cf5af496369a19c438c617e612530c46d0e8a93b99b3"
PROOFING_SHA256 = "fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909"
FIELDS = ("id", "lemma", "past", "present", "imperative", "plural")
CLITICS = ("prc0", "prc1", "prc1.5", "prc2", "prc3", "enc0", "enc1", "enc2")
VERB_RULES = {
    "past": dict(pos="verb", asp="p", per="3", num="s", gen="m", vox="a"),
    "present": dict(pos="verb", asp="i", per="3", num="s", gen="m", vox="a", mod="i"),
    "imperative": dict(pos="verb", asp="c", per="2", num="s", gen="m", vox="a", mod="i"),
}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Generator:
    """One local ABI-4 database shared across all generation requests."""
    def __init__(self, library, database):
        lib = self.lib = ctypes.CDLL(str(library.resolve()))
        pointer, string, length = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        lib.crispembed_ar_morph_abi_version.argtypes = []
        lib.crispembed_ar_morph_abi_version.restype = ctypes.c_uint32
        if lib.crispembed_ar_morph_abi_version() != 4:
            raise ValueError("This export requires the reviewed ABI 4 library")
        lib.crispembed_ar_morph_open_db.argtypes = [string, string, ctypes.c_int, string, length]
        lib.crispembed_ar_morph_open_db.restype = pointer
        lib.crispembed_ar_morph_free.argtypes = [pointer]
        lib.crispembed_ar_morph_free.restype = None
        lib.crispembed_ar_morph_generate.argtypes = [
            pointer, string, length, string, length, ctypes.POINTER(pointer),
            ctypes.POINTER(length), string, length,
        ]
        lib.crispembed_ar_morph_generate.restype = ctypes.c_int
        lib.crispembed_ar_morph_string_free.argtypes = [pointer]
        lib.crispembed_ar_morph_string_free.restype = None
        self.error = ctypes.create_string_buffer(1024)
        self.handle = lib.crispembed_ar_morph_open_db(
            os.fsencode(database), PROOFING_SHA256.encode(), 0, self.error, len(self.error)
        )
        if not self.handle:
            raise ValueError(self.error.value.decode())

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.crispembed_ar_morph_free(self.handle)
        self.handle = None

    def generate(self, lemma, features):
        word, request = lemma.encode(), json.dumps(features).encode()
        out, n = ctypes.c_void_p(), ctypes.c_size_t()
        status = self.lib.crispembed_ar_morph_generate(
            self.handle, word, len(word), request, len(request),
            ctypes.byref(out), ctypes.byref(n), self.error, len(self.error),
        )
        if status:
            raise RuntimeError(f"{lemma} {features}: {self.error.value.decode()}")
        try:
            return json.loads(ctypes.string_at(out, n.value))
        finally:
            self.lib.crispembed_ar_morph_string_free(out)


def surfaces(records, lemma, root, features):
    """Retain every distinct generated surface for the exact parent and root."""
    forms = set()
    for row in records:
        if any(row.get(k) != v for k, v in features.items()):
            raise ValueError("Native generator returned an incompatible feature")
        if (row.get("lex") != lemma or not root or row.get("root") != ".".join(root)
                or row.get("source") != "lex" or any(row.get(f, "0") != "0" for f in CLITICS)):
            continue
        surface = row["diac"]
        if not surface or any(c in surface for c in "|\t\r\n"):
            raise ValueError("Invalid generated form")
        forms.add(surface)
    return "|".join(sorted(forms))


def principal(generator, lemma, root, pos):
    if not root or "_" in lemma or "-" in lemma:
        # ABI 4 collapses lexeme suffixes. A matching unnumbered lexeme
        # would not prove identity with the original numbered sense.
        return ("",) * 4
    if pos == "verb":
        rules = VERB_RULES
    elif pos in ("noun", "adj"):
        rules = {"plural": dict(pos=pos, num="p", stt="i", cas="n")}
    else:
        return ("",) * 4
    results = {kind: surfaces(generator.generate(lemma, features), lemma, root, features)
               for kind, features in rules.items()}
    return tuple(results.get(name, "") for name in FIELDS[2:])


def build(generator, chainbank, output):
    if sha256(chainbank) != CHAINBANK_SHA256:
        raise ValueError("Pinned ChainBank pack digest mismatch")
    # ChainBank v1.3 introduces hypothetical and unattested entries. Its
    # converter withholds definitions for those markers and for missing
    # glosses. Abstain on all such IDs even if an identically spelled lemma
    # appears in Camel Morph.
    with chainbank.open(encoding="utf-8") as src:
        glossed = {line.split("\t", 2)[1] for line in src if line.startswith("definition\t")}
    stats = collections.Counter()
    lookup = functools.lru_cache(maxsize=40000)(functools.partial(principal, generator))
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                       dir=output.parent, delete=False)
    try:
        with temp as dest, chainbank.open(encoding="utf-8") as src:
            dest.write("\t".join(FIELDS) + "\n")
            previous = ""
            for line in src:
                if not line.startswith("entry\t"):
                    continue
                _, entry, lemma, root, pos, _, _ = line.rstrip("\n").split("\t")
                if entry <= previous or "|" in lemma:
                    raise ValueError("Unexpected lexical ID order or invalid headword")
                previous = entry
                stats["entries"] += 1
                stats["total_" + pos] += 1
                if entry not in glossed:
                    stats["unglossed"] += 1
                    continue
                forms = lookup(lemma, root, pos)
                if not any(forms):
                    continue
                stats["rows"] += 1
                stats["with_forms_" + pos] += 1
                if all(forms[:3]):
                    stats["full_verb"] += 1
                for field, variants in zip(FIELDS[2:], forms):
                    if variants:
                        stats[field] += 1
                        stats["surfaces_" + field] += 1 + variants.count("|")
                dest.write("\t".join((entry, lemma, *forms)) + "\n")
        Path(temp.name).replace(output)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return dict(stats, bytes=output.stat().st_size, sha256=sha256(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="crispembed-ar-morph shared library")
    parser.add_argument("database", type=Path, help="Camel Morph proofing-bin v1.0")
    parser.add_argument("chainbank", type=Path, help="Pinned ChainBank v1.3 .lex")
    parser.add_argument("output", type=Path, help="Generated forms.tsv")
    args = parser.parse_args()
    if args.output.resolve() in (p.resolve() for p in (args.database, args.chainbank, args.library)):
        parser.error("Output must be separate from inputs")
    with Generator(args.library, args.database) as generator:
        print(json.dumps(build(generator, args.chainbank, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
