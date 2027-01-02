"""Screen additional Arabic readings against the pilot splits and both reader panels."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys
from paired_arabic import fetch, panel

INDEX = "https://raw.githubusercontent.com/CrispStrobe/CrispFolio/3ff113de0e25ff1dd6245eaef63c903d19d373f7/tool/arabic_vocalized_index.json"
DIGEST = "32dd45bfd265eb6ee285597e90bb944e07c74ddf0ea750fab96568d722e9f25c"
MIRROR = "5ec2388aa6409b00ce03a2cde7f2efefbbe386d6"
FRESH = "al-kafi-vol-7-book-7"


def encode(row):
    return " ".join(w + ":" + "".join(format(x, "x") if x >= 0 else "f" for x in d) for w, d in row)


def decode(line):
    row = []
    for item in line.split():
        w, labels = item.split(":")
        if not w or len(w) != len(labels):
            raise ValueError("invalid alignment")
        row.append((w, [-100 if v == "f" else int(v, 16) for v in labels]))
    return row


def additional(cache, entry):
    from arabic import BASE, words
    name = entry["sha256"]
    path = cache / name
    if not path.exists():
        path.write_bytes(fetch(BASE + entry.get("revision", MIRROR) + "/" + entry["path"], name))
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != name:
        raise ValueError("source changed")
    records = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    for n, (ref, text) in enumerate(records, 1):
        yield list(words(text))
    if n != entry["passages"]:
        raise ValueError(entry["id"])


def novel_spans(row, protected, minimum=8):
    """Remove the union of protected eight-word spans. Never join across a cut."""
    tokens = [w.translate(str.maketrans("أآإى", "اااي")) for w, _ in row]
    if " ".join(tokens) in protected:
        return
    start = 0
    for i in range(len(row)-7):
        if " ".join(tokens[i:i+8]) in protected:
            if i-start >= minimum:
                yield row[start:i]
            start = i+8
    if len(row)-start >= minimum:
        yield row[start:]


def prepare_data(runtime, out, spans=False):
    sys.path.insert(0, str(runtime / "tools/diacritics/train"))
    from arabic import prepare, keys
    cache = Path("arabic-cache")
    out.mkdir(exist_ok=True, parents=True)
    groups, counts = prepare(cache)
    if counts != json.loads((runtime / "docs/validation/nlp/vowels/train.json").read_text())["counts"]:
        raise ValueError("pilot split changed")
    pilot = {k for role, rows in groups.values() if role == "train" for row in rows for k in keys(row)}
    protected = {k for role, rows in groups.values() if role != "train" for row in rows for k in keys(row)}
    for subset, reserve, count in (("initial", False, 66), ("reserve", True, 259)):
        records = list(panel(cache, reserve))
        if len(records) != count:
            raise ValueError("reader panel changed")
        with (out / (subset + ".txt")).open("w") as stream:
            for book, _, _, row in records:
                protected.update(keys(row))
                print(book, encode(row), sep="\t", file=stream)
    with (out / "dev.txt").open("w") as stream:
        for name, (role, rows) in groups.items():
            if role == "dev":
                for row in rows:
                    print(name, encode(row), sep="\t", file=stream)
    sources = []
    for e in json.loads(fetch(INDEX, DIGEST)):
        work = e["id"].split("/")[1]
        if e["source"] == "hadith-api" and e["licence"] == "Unlicense":
            sources.append(("hadith", e))
        if e["source"] == "thaqalayn" and e["licence"] == "CC-BY-4.0":
            if work.startswith(("al-kafi-vol-7-", "al-kafi-vol-5-")):
                sources.append(("fresh" if work == FRESH else "related", e))
            if work in ["tahdhib-al-ahkam"] + [f"tahdhib-al-ahkam-vol-{i}" for i in range(2, 6)]:
                sources.append(("control" if work.endswith("-5") else "related", e))
    order = ("control", "fresh", "related", "hadith")
    if Counter(role for role, _ in sources) != dict(control=1, fresh=1, related=10, hadith=7):
        raise ValueError("inventory changed")
    stats = {}
    seen = set()
    with (out / "fit.txt").open("w") as train, (out / "fresh.txt").open("w") as test:
        def keep(row, role, count):
            normalized = " ".join(w for w, _ in row).translate(str.maketrans("أآإى", "اااي"))
            if not row or normalized in seen or keys(row) & protected:
                count["overlap"] += 1
                return
            if sum(any(x > 0 for x in d) for w, d in row) < .85 * len(row):
                count["sparse"] += 1
                return
            seen.add(normalized)
            count.update(rows=1, words=len(row), scored=sum(min(d) >= 0 and max(d) > 0 for w, d in row))
            print(role, encode(row), sep="\t", file=train)
        for role, entry in sorted(sources, key=lambda x: order.index(x[0])):
            counts = Counter()
            if role == "related" and "pilot" not in stats:
                base = Counter()
                for kind, rows in groups.values():
                    if kind == "train":
                        for row in rows:
                            keep(row, "pilot", base)
                stats["pilot"] = base
            for row in additional(cache, entry):
                if not row:
                    counts["empty"] += 1
                    continue
                if role in ("control", "fresh"):
                    grams = keys(row)
                    if role == "fresh":
                        if grams & protected or grams & pilot:
                            counts["overlap"] += 1
                            continue
                        print(entry["id"], encode(row), sep="\t", file=test)
                    protected.update(grams)
                    counts.update(rows=1, words=len(row))
                elif spans and role == "related" and keys(row) & protected:
                    counts["cut_reports"] += 1
                    for segment in novel_spans(row, protected):
                        if keys(segment) & protected:
                            raise ValueError("protected text in retained span")
                        before = counts["scored"]
                        keep(segment, role, counts)
                        counts["recovered"] += counts["scored"] - before
                else:
                    keep(row, role, counts)
            stats[entry["id"]] = dict(counts, role=role)
            print(entry["id"], counts, flush=True)
    (out / "sources.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spans", action="store_true")
    args = parser.parse_args()
    prepare_data(args.runtime, args.out, args.spans)
