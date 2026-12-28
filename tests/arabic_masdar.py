#!/usr/bin/env python3
"""Offline source-contract test for the combined dictionary's masdar candidates.

Not a gold linguistic accuracy evaluation: ChainBank's derivational class is
not proof that each candidate denotes the verb's action. Compare source rows,
not model-generated labels or root-family membership.
"""
import argparse
import collections
import csv
import hashlib
import json
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("exe")
parser.add_argument("db")
parser.add_argument("csv")
parser.add_argument("compact")
parser.add_argument("--text")
a = parser.parse_args()
with open(a.csv, "rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == "bcf3a4f15f7ea5edba24ade243196ecd04dd3b80afaadaaf80464571e6e38e7c"
sha = "fc9d9109ddb5430da94def715df05b563cb37ffaec508f3514668ded19438909"
# Source classes are case inconsistent.
classes = {"n_verb_" + roman for roman in ("i","ii","iii","iv","v","vi","vii","viii","ix","x","!")}
classes.update(("n_verb", "n_quad_verb_i", "n_quad_verb_iv", "masdar_m", "n_masdar"))
bw = dict(zip("AbtvjHxd*rzs$SDTZEgfqklmnhwy><&}", "ابتثجحخدذرزسشصضطظعغفقكلمنهويأإؤئ"))
rows = collections.defaultdict(list)
with open(a.csv, encoding="utf-8-sig", newline="") as f:
    for n, r in enumerate(csv.DictReader(f), 2):
        if r["PAR_POS"] != "verb" or r["POS"] != "noun" or r["DER_CLASS"].lower() not in classes:
            continue
        radicals = r["ROOT"].split(".")
        if len(radicals) not in (3, 4) or not all(c in bw for c in radicals):
            continue
        root = "".join(bw[c] for c in radicals)
        rows[r["PAR_LEMMA_AR"], root].append((r["LEMMA_Ar"], r["DER_CLASS"], f"chainbank_v1.3.csv:{n}"))

def query(word, pack):
    return json.loads(subprocess.check_output([a.exe, "--db", a.db, sha, word, pack]))

words = ["استغفر", "غفر", "كتب", "قال", "سأل", "شد", "مد", "أكل", "أخذ", "باع",
         "ارتقى", "مشى", "دعا", "استعمل", "علّم", "علم", "أحسن", "تذكر",
         "شارك", "زلزل", "عقل", "ذبح", "مغفر", "غغغغغغغغ"]
count = edges = nonempty = 0
for word in words:
    r = query(word, a.compact)
    if a.text:
        assert r == query(word, a.text), (word, "text/compact disagreement")
    for c in r["candidates"]:
        if c["pos"] != "verb":
            assert "masdarCandidates" not in c
            continue
        count += 1
        roots = {entry.get("root", "").replace(".", "") for entry in r["analyses"]
                 if entry.get("lex") == c["lemma"] and entry.get("pos") == "verb"}
        expected = {(lemma, cls, ref) for root in roots for lemma, cls, ref in rows[c["lemma"], root]}
        got = {(e["lemma"], e["relation"].split(":", 1)[1], e["reference"]) for e in c["masdarCandidates"]}
        assert got == expected, (word, c["lemma"], expected - got, got - expected)
        for e in c["masdarCandidates"]:
            assert e["evidence"] == "unreviewed-derivation"
            assert e["source"] == "arabic-chainbank-v1.3" and e["license"] == "CC-BY-4.0"
            assert e["sourceRevision"] == "d41ab8a7bbb7b9573c3000c7aee7ecc177c6a5a5"
            assert e["root"] in roots and e["parentEntry"] != e["targetEntry"]
            assert e["category"] in {"verbal-noun-class", "mim-masdar-class", "nominal-masdar-class"}
        if got:
            nonempty += 1
        edges += len(got)
    if word == "استغفر":
        c = next(c for c in r["candidates"] if c["lemma"] == "ٱِسْتَغْفَر")
        assert "ٱِسْتِغْفَار" in {e["lemma"] for e in c["masdarCandidates"]}
        assert "غُفْرَان" not in {e["lemma"] for e in c["masdarCandidates"]}
    if word == "كتب":
        c = next(c for c in r["candidates"] if c["lemma"] == "كَتَب")
        got = {e["lemma"] for e in c["masdarCandidates"]}
        assert "كِتَابَة" in got and "مَكْتَب" not in got and "كَاتِب" not in got
    if word == "غغغغغغغغ":
        assert not r["candidates"]
print(f"{len(words)} queries, {count} verb candidates, {nonempty} with evidenced derivations, {edges} source edges; source-contract parity")
