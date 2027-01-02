"""Audit Arabic tag and name options on aligned Al-Ansari reference cases."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from arabic_passage_audit import SHA, SOURCE, source_rows
from check_names import MODEL, check, digest, read, run
from check_learned_splits import partition
from check_pud_tags import surface


def coarse(pos):
    return "CONJ" if pos in {"CCONJ", "SCONJ"} else pos


def reference_arm(key):
    return {"both": "names", "org": "names", "first": "names", "pair": "first"}.get(key, "native")


def evaluate(rows, fmt, options):
    texts = [row.text for row in rows]
    predictions = {key: run(texts, fmt, *flags) for key, flags in options.items()}
    article = defaultdict(Counter)
    changes = defaultdict(lambda: defaultdict(Counter))
    for i, row in enumerate(rows):
        ref = dict(zip(row.spans, row.tags, strict=True))
        totals = article[row.work]
        totals.update(passages=1, references=len(ref))
        tags, original = {}, predictions["native"][i]
        for key, output in predictions.items():
            obj = output[i]
            if fmt == "json":
                check(original["native"] == obj["native"], "native document changed")
                obj = surface(obj)
            check(len(partition(row.text, obj)) == len(obj), "duplicate interval")
            if key == "native":
                baseline = obj
            else:
                for a, b in zip(baseline, obj, strict=True):
                    check(dict(a, upos=b["upos"]) == b, "option changed alignment")
            tags[key] = {(p["start_byte"], p["end_byte"]): coarse(p["upos"]) for p in obj}
        register = "classical" if row.work.startswith("CB-") else "modern"
        for span in ref.keys() & tags["native"].keys():
            totals["matched"] += 1
            gold = ref[span]
            for key, pred in tags.items():
                totals[key] += pred[span] == gold
                if key == "native":
                    continue
                parent = reference_arm(key)
                prev = tags[parent][span]
                if prev == pred[span]:
                    continue
                effect = "fixed" if gold == pred[span] else "lost" if gold == prev else "still_wrong"
                changes[register][key][effect] += 1
    results = {}
    for family in ("classical", "modern"):
        matched = {k: v for k, v in article.items() if k.startswith("CB-") == (family == "classical")}
        counts = Counter()
        for v in matched.values():
            counts.update(v)
        for key in options:
            if key == "native":
                continue
            parent = reference_arm(key)
            delta = changes[family][key]
            check(counts[key]-counts[parent] == delta["fixed"]-delta["lost"], "effect count mismatch")
        results[family] = dict(totals=counts, by_text=matched, effects=changes[family])
    return results


def main(args):
    check(digest(args.archive) == SHA, "wrong Al-Ansari archive")
    check(digest(MODEL) == read(Path("validation/names/names.json"))["model"], "wrong Arabic Q8")
    rows, _ = source_rows(args.archive)
    report = dict(archive=SHA, source=SOURCE, gguf=digest(MODEL), runtime=digest(Path("src/document.cpp")),
                  scorer=digest(Path(__file__)))
    options = dict(native=[], names=["--resolve-names"], pud=["--pud-tags"],
                   both=["--resolve-names", "--pud-tags"])
    if args.pair:
        first, pair = args.pair
        options["org"] = ["--resolve-names=per-loc-org"]
        options["first"] = ["--resolve-names", "--name-model", first]
        options["pair"] = ["--resolve-names", "--name-model", pair]
        report["models"] = [digest(first), digest(pair)]
    for fmt in ("components", "json"):
        report[fmt] = evaluate(rows, fmt, options)
        for register, data in report[fmt].items():
            print(fmt, register, data["totals"], flush=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pair", type=Path, nargs=2, metavar=("FIRST", "PAIR"))
    main(parser.parse_args())
