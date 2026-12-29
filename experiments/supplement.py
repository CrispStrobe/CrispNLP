"""Audit the later Greek teaching readers and Hebrew transcriptions separately."""
import hashlib
import json
from pathlib import Path
import re
import sys
import requests
from folio import BASE, checked, fold, lexicon

ROOT = "https://raw.githubusercontent.com/CrispStrobe/CrispFolio/b99448777c6f188ba5f4a42d3681a511bb9b5b93/tool/"


def metadata(name):
    response = requests.get(ROOT + name + ".json", timeout=60)
    response.raise_for_status()
    return response.json()


def hebrew(name):
    meta = metadata(name + "_revision")
    works = json.loads(checked(ROOT + name + "_editions.json", meta["registry_sha256"]))["works"]
    totals = {}
    for work in works:
        counts = totals.setdefault(work["licence"], dict(editions=0, words=0, marked=0))
        counts["editions"] += 1
        counts["words"] += work["pointing"]["hebrew_script_words"]
        counts["marked"] += work["pointing"]["marked_vowel_words"]
    return dict(revision=meta["revision"], licences=totals)


def greek():
    meta = metadata("learning_readers_supplement_receipt")
    lookup = lexicon("grc")
    counts = {}
    for file in meta["files"]:
        if not file["path"].endswith("/readings.tsv"):
            continue
        response = requests.get(BASE + meta["revision"] + "/" + file["path"], timeout=60)
        response.raise_for_status()
        raw = response.content
        if len(raw) != file["size"] or hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() != file["oid"]:
            raise ValueError(file["path"])
        # Count Greek-script sequences in all columns, including any Greek headings.
        tokens = re.findall(r"[α-ω]+", fold(raw.decode("utf-8-sig")))
        counts[file["path"].split("/")[-2]] = dict(tokens=len(tokens), headword=sum(t in lookup for t in tokens))
    if len(counts) != meta["verified_editions"]:
        raise ValueError("unverified reader")
    return dict(revision=meta["revision"], licence=meta["licence"], readers=counts)


if __name__ == "__main__":
    result = {name: hebrew(name) for name in ("otzar_gap", "otzar_biur")}
    result["greek"] = greek()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")
