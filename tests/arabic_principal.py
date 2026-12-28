#!/usr/bin/env python3
"""Check every exported link and round-trip generated examples through ABI 4.

Usage: python3 tests/arabic_principal.py LIBRARY DATABASE chainbank.lex forms.tsv [--all]

Checking a generator against its own analyzer measures consistency. It cannot
establish that a particular reading or plural is suitable for a given sense.
"""
import argparse
import collections
import ctypes
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_arabic_principal import (  # noqa: E402
    CHAINBANK_SHA256, FIELDS, Generator, principal, sha256, surfaces,
)

SIDECAR_SHA256 = "f62134833d4f7638b5e6e453c88d8f73920613fab8c09c1bb86c6e9ed8ed90bd"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_filter():
    candidate = dict(lex="كِتَاب", root="ك.ت.ب", diac="كُتُبٌ", pos="noun", source="lex")
    records = [candidate, candidate.copy()]
    for key, value in [("root", "ك.ب.ت"), ("source", "backoff"), ("prc1.5", "Al_det"),
                       ("lex", "كِتَاب_1"), ("enc0", "3ms_pron")]:
        records.append(dict(candidate, diac="reject", **{key: value}))
    require(surfaces(records, "كِتَاب", "كتب", {"pos": "noun"}) == "كُتُبٌ", "filter leak")
    for lemma, root in (("قَال_1", "قول"), ("قَال", "")):
        require(not any(principal(None, lemma, root, "verb")), "insufficient identity")
    try:
        surfaces([dict(candidate, diac="a|b")], "كِتَاب", "كتب", {"pos": "noun"})
    except ValueError:
        pass
    else:
        raise ValueError("Delimiter accepted inside surface")


def read(chainbank, sidecar):
    require(sha256(chainbank) == CHAINBANK_SHA256, "Unexpected input")
    require(sha256(sidecar) == SIDECAR_SHA256, "Generated data differs from the reviewed build")
    glossed, entries, forms = set(), {}, {}
    with chainbank.open(encoding="utf-8") as src:
        for line in src:
            fields = line.rstrip("\n").split("\t")
            if fields[0] == "entry":
                entries[fields[1]] = tuple(fields[2:5])
            elif fields[0] == "definition":
                glossed.add(fields[1])
    with sidecar.open(encoding="utf-8", newline="") as src:
        require(src.readline() == "\t".join(FIELDS) + "\n", "Header")
        previous = ""
        for line in src:
            require(line.endswith("\n") and "\r" not in line, "Expected LF")
            entry, lemma, past, present, imperative, plural = line[:-1].split("\t")
            require(previous < entry and entry in glossed, entry)
            previous = entry
            source_lemma, root, pos = entries[entry]
            require(source_lemma == lemma and root and "_" not in lemma and "-" not in lemma, entry)
            if pos == "verb":
                require(not plural and (past or present or imperative), entry)
            else:
                require(pos in ("noun", "adj") and plural and not (past or present or imperative), entry)
            cells = (past, present, imperative, plural)
            for cell in cells:
                if not cell:
                    continue
                choices = cell.split("|")
                require(all(choices) and choices == sorted(set(choices)), entry)
            forms[entry] = cells
    require(len(entries) == 38883, "ChainBank size")
    return entries, forms


def analyze(native, surface):
    word = surface.encode()
    result, size = ctypes.c_void_p(), ctypes.c_size_t()
    analyze_word = native.lib.crispembed_ar_morph_analyze
    analyze_word.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
                             ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
                             ctypes.c_char_p, ctypes.c_size_t]
    analyze_word.restype = ctypes.c_int
    status = analyze_word(native.handle, word, len(word), ctypes.byref(result), ctypes.byref(size),
                          native.error, len(native.error))
    if status:
        raise RuntimeError(native.error.value.decode())
    try:
        return json.loads(ctypes.string_at(result, size.value))
    finally:
        native.lib.crispembed_ar_morph_string_free(result)


def check_roundtrips(native, entries, forms, exhaustive):
    expected = {
        ("قَال", "قول", "verb"): ("قَالَ", "يَقُولُ", "قُلْ", ""),
        ("كَتَب", "كتب", "verb"): ("كَتَبَ", "يَكْتُبُ", "اُكْتُبْ", ""),
        ("بَاع", "بيع", "verb"): ("", "يَبِيعُ", "بِعْ", ""),
        ("وَعَد", "وعد", "verb"): ("", "", "عِدْ", ""),
        ("رَمَى", "رمي", "verb"): ("", "", "اِرْمِ", ""),
        ("سَأَل", "سأل", "verb"): ("", "", "اِسْأَلْ", ""),
        ("مَدّ", "مدد", "verb"): ("", "", "مُدَّ", ""),
        ("دَحْرَج", "دحرج", "verb"): ("", "", "دَحْرِجْ", ""),
        ("ٱِسْتَغْفَر", "غفر", "verb"): ("اِسْتَغْفَرَ", "يَسْتَغْفِرُ", "اِسْتَغْفِرْ", ""),
        ("كِتَاب", "كتب", "noun"): ("", "", "", "كُتُبٌ"),
        ("مَدْرَسَة", "درس", "noun"): ("", "", "", "مَدَارِسُ"),
        ("رَجُل", "رجل", "noun"): ("", "", "", "رِجَالٌ"),
    }
    by_key = {entries[i]: i for i in forms}
    for key, cases in expected.items():
        actual = forms[by_key[key]]
        for given, want in zip(actual, cases):
            require(not want or want in given.split("|"), f"{key} expected {want} among {given}")
    require("رِجَالَاتٌ" in forms[by_key["رَجُل", "رجل", "noun"]][3].split("|"),
            "Missing secondary plural")
    # Independent analysis uses surface segmentation and feature recovery.
    filters = [
        dict(asp="p", vox="a", per="3", gen="m", num="s"),
        dict(asp="i", vox="a", per="3", gen="m", num="s", mod="i"),
        dict(asp="c", vox="a", per="2", gen="m", num="s", mod="i"),
        dict(num="p", stt="i", cas="n"),
    ]
    tested = collections.Counter()
    ids = set(forms) if exhaustive else set(random.Random(1501).sample(sorted(forms), 300))
    ids.update(by_key[k] for k in expected)
    for entry in sorted(ids):
        lemma, root, pos = entries[entry]
        for kind, field, features in zip(FIELDS[2:], forms[entry], filters):
            for form in field.split("|") if field else []:
                query = dict(features, lex=lemma, root=".".join(root), pos=pos, diac=form)
                analyses = analyze(native, form)
                require(any(all(r.get(k) == v for k, v in query.items()) for r in analyses),
                        f"Failed roundtrip {entry}: {query}")
                tested[kind] += 1
    print(f"{len(forms)} records validated, {sum(tested.values())} round trips {dict(tested)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "database", "chainbank", "sidecar"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--all", action="store_true", help="Reanalyze every generated surface")
    args = parser.parse_args()
    verify_filter()
    entries, forms = read(args.chainbank, args.sidecar)
    with Generator(args.library, args.database) as native:
        check_roundtrips(native, entries, forms, args.all)
