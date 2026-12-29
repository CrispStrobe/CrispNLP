"""Compare frozen Q8 models on one in eight reports per protected test volume."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import sys

from ichkil_model import DIGESTS, original
from test_adapt_ichkil import check_cli, run
from test_mixed import compare_reports, verify


def main():
    runtime, binary, folder, target = sys.argv[1:]
    runtime, folder = Path(runtime), Path(folder)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare
    check_cli(binary)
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
    rows = []
    for book, (role, reports) in sorted(groups.items()):
        if role == "test":
            result["population"][book] = len(reports)
            indices = sorted(rng.sample(range(len(reports)), (len(reports)+7)//8))
            rows.extend((book, reports[i]) for i in indices)
    if sum(result["population"].values()) != 954 or len(result["population"]) != 2:
        raise ValueError("unexpected test inventory")
    print(result["population"], len(rows), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(lambda model: run(binary, model, rows, None), (baseline, candidate))
    for variant, pair in {"raw": (a[0], b[0]), "matched": (a[1], b[1]), "overall": (a[0], b[1])}.items():
        report = compare_reports(rows, *pair)
        result["comparisons"][variant] = report
        print(variant, report["total"], flush=True)
    Path(target).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
