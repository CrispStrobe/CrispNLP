"""Measure frozen Q8 models on a fixed sample or both complete protected volumes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

from ichkil_model import DIGESTS, original
from test_adapt_ichkil import check_cli, run
from test_mixed import compare_reports, verify


def select(rows, indices):
    return [rows[i] for i in indices]


def comparison(rows, a, b):
    results = {}
    for variant, pair in {"raw": (a[0], b[0]), "matched": (a[1], b[1]), "overall": (a[0], b[1])}.items():
        report = compare_reports(rows, *pair)
        results[variant] = report
        print(variant, report["total"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "binary", "folder", "target"):
        parser.add_argument(name)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    runtime, folder = Path(args.runtime), Path(args.folder)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare
    check_cli(args.binary)
    baseline = original(Path("."), "q8_0")
    train = json.loads((folder/"adapted.json").read_text())
    candidate = folder/"adapted-q8_0.gguf"
    verify(candidate, train["q8_0"]["sha256"])
    groups, inventory = prepare(Path("arabic-cache"))
    original_split = runtime/"docs/validation/nlp/vowels/train.json"
    if inventory != json.loads(original_split.read_text())["counts"]:
        raise ValueError("pilot split changed")
    result = dict(baseline=DIGESTS["q8_0"], candidate=train["q8_0"]["sha256"],
                  seed=291249, population={}, comparisons={})
    rng = random.Random(result["seed"])
    rows, sample = [], []
    for book, (role, reports) in sorted(groups.items()):
        if role == "test":
            result["population"][book] = len(reports)
            indices = sorted(rng.sample(range(len(reports)), (len(reports)+7)//8))
            sample.extend(len(rows)+i for i in indices)
            rows.extend((book, report) for report in reports)
    if len(rows) != 954 or len(result["population"]) != 2 or len(sample) != 120:
        raise ValueError("unexpected test inventory")
    if not args.complete:
        rows = select(rows, sample)
    print(result["population"], len(rows), flush=True)
    # Split by report only. Each process restores complete lines with a single native thread.
    shards = 2 if args.complete else 1
    with ThreadPoolExecutor(max_workers=2*shards) as pool:
        jobs = {(m, i): pool.submit(run, args.binary, model, rows[i::shards], None)
                for m, model in enumerate((baseline, candidate)) for i in range(shards)}
        predictions = []
        for m in range(2):
            outputs = [jobs[m, i].result() for i in range(shards)]
            predictions.append([[outputs[i % shards][kind][i // shards] for i in range(len(rows))]
                                for kind in (0, 1)])
    result["comparisons"] = comparison(rows, *predictions)
    if args.complete:
        sampled = set(sample)
        remainder = [i for i in range(len(rows)) if i not in sampled]
        for name, subset in (("sample", sample), ("remainder", remainder)):
            result[name] = comparison(select(rows, subset),
                                      *[[select(lines, subset) for lines in pair] for pair in predictions])
    Path(args.target).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
