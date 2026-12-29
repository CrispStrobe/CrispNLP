"""Reproduce the published Arabic panel and measure paired whole-word errors."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys

import requests


def fetch(url, digest):
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != digest:
        raise ValueError(f"source changed: {url}")
    return response.content


def panel(cache, reserve=False):
    from arabic import BASE, prepare, keys, words
    from devotional import PINS
    splits, _ = prepare(cache)
    seen = {key for _, rows in splits.values() for row in rows for key in keys(row)}
    for record in json.loads(PINS.read_text()):
        if record["licence"] != "CC-BY-4.0" or record["source"] != "thaqalayn":
            raise ValueError(record["id"])
        data = fetch(BASE + record["revision"] + "/" + record["path"], record["sha256"])
        reports = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
        if len(reports) != record["passages"]:
            raise ValueError("wrong number of reports")
        pool, exact = [], set()
        for ref, text in reports:
            row = list(words(text))
            plain = " ".join(w for w, _ in row)
            if row and plain not in exact and not keys(row) & seen:
                pool.append((ref, plain, row))
                exact.add(plain)
        for _, _, row in pool:
            seen.update(keys(row))
        for index, (ref, plain, row) in enumerate(pool):
            if (index % 5 != 0) == reserve:
                yield record["id"], ref, plain, row


def paired(gold, left, right):
    counts = Counter()
    for (a, labels), (b, x), (c, y) in zip(gold, left, right, strict=True):
        if not a == b == c or not len(labels) == len(x) == len(y):
            raise ValueError("misaligned input")
        if min(labels) < 0 or max(labels) == 0:
            continue
        category = {(True, True): "both", (True, False): "pilot_only",
                    (False, True): "ichkil_only", (False, False): "neither"}
        counts[category[labels == x, labels == y]] += 1
        counts["same_wrong"] += x == y and x != labels
        counts["splice"] += labels[:-1] in (x[:-1], y[:-1]) and labels[-1] in (x[-1], y[-1])
        counts["letter_choice"] += all(g in (i, j) for g, i, j in zip(labels, x, y))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import words
    from devotional import EXPECTED
    from eval_arabic import Diacritizer, compare
    urls = {
        "pilot": "CrispTashkeel-GGUF/resolve/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf",
        "ichkil": "ichkil-GGUF/resolve/main/ichkil-q8_0.gguf",
    }
    engines, works = {}, {}
    try:
        for name, url in urls.items():
            path = Path(name + ".gguf")
            path.write_bytes(fetch("https://huggingface.co/cstr/" + url, EXPECTED[name]))
            engines[name] = Diacritizer(str(args.library), str(path))
        for book, ref, plain, row in panel(Path("arabic-cache")):
            work = works.setdefault(book, dict(pilot=Counter(), ichkil=Counter(), reports=[]))
            predictions = {}
            for name, model in engines.items():
                predictions[name] = list(words(model.restore(plain)))
                compare(row, predictions[name], work[name])
            work["reports"].append(dict(ref=ref, **paired(row, predictions["pilot"], predictions["ichkil"])))
    finally:
        for model in engines.values():
            model.close()
    frozen = json.loads((args.runtime / "docs/validation/nlp/vowels/devotional.json").read_text())
    if works.keys() != frozen["works"].keys():
        raise ValueError("book list changed")
    total = Counter()
    for book, work in works.items():
        for name in urls:
            if work[name] != frozen["works"][book]["scores"][name]:
                raise ValueError((book, name, work[name]))
        for report in work["reports"]:
            total.update({k: v for k, v in report.items() if k != "ref"})
    print(total)
    args.output.write_text(json.dumps(dict(works=works, total=total), indent=2) + "\n")


if __name__ == "__main__":
    main()
