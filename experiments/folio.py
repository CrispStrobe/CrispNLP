"""Checked lexical candidates and independent vocabulary probes. No automatic gold labels."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import io
import json
import re
import sys
import unicodedata as ud
import xml.etree.ElementTree as ET

import requests

BASE = "https://huggingface.co/datasets/cstr/crispfolio-sources/resolve/"
FOLIO = "https://raw.githubusercontent.com/CrispStrobe/CrispFolio/8d572a9c2337094a635b951d0ab59f8cd53e9f06/tool/"


def checked(url, digest):
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    raw = response.content
    actual = hashlib.sha256(raw).hexdigest()
    if actual != digest:
        raise ValueError(f"{url} changed: {actual}")
    return raw


def fold(word):
    return "".join(c for c in ud.normalize("NFD", word.casefold()) if ud.category(c) != "Mn")


def lexicon(lang):
    pairs = defaultdict(set)
    if lang == "ar":
        data = checked(BASE + "f6386aedea224dd6841c7654f9348eeb32c6523b/lexical/v2/arabic-chainbank-v1.3/forms.tsv",
                       "f62134833d4f7638b5e6e453c88d8f73920613fab8c09c1bb86c6e9ed8ed90bd")
        rows = csv.reader(io.StringIO(data.decode()), delimiter="\t", quoting=csv.QUOTE_NONE)
        if next(rows) != ["id", "lemma", "past", "present", "imperative", "plural"]:
            raise ValueError("unexpected principal form schema")
        for count, (key, lemma, *fields) in enumerate(rows, 1):
            if len(fields) != 4:
                raise ValueError(key)
            lemma = re.sub("_[123]$", "", lemma)
            for column in fields:
                for form in column.split("|"):
                    if form:
                        pairs[fold(form)].add((lemma, form))
        if count != 28230:
            raise ValueError(count)
    elif lang == "grc":
        data = checked(BASE + "b7d73c0eb3aa74f38e58e0106227c2fc009a7053/learning/tier-a/dodson-greek-lexicon/dodson.xml",
                       "39c6cb8053ef0adeffac7bbec1d1bc4f96c69424f8e6668f19b4244d3f234639")
        rows = ET.fromstring(data).findall("{*}entry")
        if len(rows) != 5410:
            raise ValueError(len(rows))
        for row in rows:
            lemma = row.attrib["n"].rsplit(" | ", 1)[0].strip()
            pairs[fold(lemma)].add((lemma, lemma))
    else:
        raise ValueError(lang)
    print(lang, hashlib.sha256(data).hexdigest(), len(pairs), flush=True)
    return pairs


def conllu(path):
    for line in Path(path).read_text().splitlines():
        cols = line.split("\t")
        if len(cols) >= 6 and cols[0].isdigit() and cols[2] != "_" and cols[3] not in ("PUNCT", "SYM"):
            yield cols[1], cols[2]


def greek(path, dev):
    seen = set()
    for item in csv.DictReader(Path(path).open(), delimiter="\t", quoting=csv.QUOTE_NONE):
        book = item["ref"].split()[0]
        if book in ("JHN", "JAS") or (book in ("LUK", "EPH", "PHP")) != dev or item["xml:id"] in seen:
            continue
        seen.add(item["xml:id"])
        if item["text"] and " " not in item["text"] and item["lemma"]:
            yield item["text"], item["lemma"]


def coverage(lang, train, dev, pairs):
    known = defaultdict(set)
    for word, lemma in train:
        known[fold(word)].add(lemma)
    stats = Counter()
    for word, lemma in dev:
        key = fold(word)
        candidates = {entry for entry, _ in pairs.get(key, ())}
        stats["targets"] += 1
        stats["training_exact"] += lemma in known[key]
        stats["lexical_surface"] += bool(candidates)
        stats["added_exact"] += lemma in candidates - known[key]
        stats["added_folded"] += fold(lemma) in set(map(fold, candidates)) - set(map(fold, known[key]))
        stats["headword"] += any(fold(x) == fold(lemma) for x, _ in pairs.get(fold(lemma), ()))
    return stats


def prose(lang):
    if lang == "he":
        raw = checked(BASE + "84a2cb41a89dd5444d6227a3e72b358062667895/authors/moses-isserles/works/responsa-of-rema/sefaria-otz-10da1aeb1ff2/he-json.json",
                      "c199f951218f69841595575a8a60226cce2ee393e79d03430b16828dda14f6bc")
        def flatten(x):
            if isinstance(x, dict):
                for part in x.values():
                    yield from flatten(part)
            if isinstance(x, str):
                yield re.sub("<[^>]+>", " ", x)
            elif isinstance(x, list):
                for part in x:
                    yield from flatten(part)
        return re.findall("[א-ת]+", " ".join(flatten(json.loads(raw)["text"])))
    if lang == "la":
        raw = checked(BASE + "814be38be344f3dd50b5c589ea5f90740e915a71/authors/dionysius-the-areopagite/works/on-the-divine-names/vetera-novis/la-tei.xml",
                      "b40dc41d6ea25022dffc5155dc5e40e67d6901de62759a4bcf3572d8a5995f63")
        return re.findall("[A-Za-z]+", " ".join(ET.fromstring(raw).find(".//{*}body").itertext()))
    if lang == "fa":
        registry = requests.get(FOLIO + "persian_works.json", timeout=60)
        registry.raise_for_status()
        meta = registry.json()
        if meta["licence"] != "CC-BY-SA-4.0" or meta["commit"] != "1d9ec2450d62874f60dc5fd9e6c55c7048c5a36c":
            raise ValueError("Persian source changed")
        url = "https://raw.githubusercontent.com/PersDigUMD/PDL/" + meta["commit"] + "/data/" + meta["works"][0]["file"]
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        return re.findall("[\u0621-\u064a\u067e\u0686\u0698\u06af\u06a9\u06cc\u200c]+",
                          " ".join(ET.fromstring(response.content).find(".//{*}body").itertext()))
    raise ValueError(lang)


def main():
    out = Path(sys.argv[1])
    results = {}
    for lang in ("ar", "grc", "he", "la", "fa"):
        if lang in ("ar", "grc"):
            pairs = lexicon(lang)
            if lang == "ar":
                train, dev = (conllu("inputs/ud/ar_padt-ud-" + split + ".conllu") for split in ("train", "dev"))
            else:
                train, dev = (greek("inputs/grc.tsv", flag) for flag in (False, True))
            stats = coverage(lang, train, dev, pairs)
        else:
            words = prose(lang)
            path = {"he": "inputs/he-train.conllu", "la": "inputs/ud/la_llct-ud-train.conllu",
                    "fa": "inputs/ud/fa_seraji-ud-train.conllu"}[lang]
            known = {fold(word) for word, _ in conllu(path)}
            if not words or not known:
                raise ValueError(lang)
            stats = dict(tokens=len(words), seen=sum(fold(w) in known for w in words),
                         types=len(set(words)), seen_types=sum(fold(w) in known for w in set(words)))
        results[lang] = stats
        print(lang, stats, flush=True)
        out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
