"""Measure Arabic news margin calibration at identical component boundaries."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

from check_news_pack import analyze, inspect
from check_news_pos import (
    BINARY, MODEL, SHA, check, component_rows, digest, partition, prepare, read, source_rows, ud,
)
from check_news_splits import CONTEXT, EMBED, SPLIT, intervals
from check_passage_pos import coarse


def compare(rows, before, packed, options, expected, treebank=False, passages=False):
    totals = [Counter(), Counter()]
    effects, errors, changes = Counter(), Counter(), defaultdict(Counter)
    docs = defaultdict(lambda: [Counter(), Counter()])
    outputs = [hashlib.sha256(), hashlib.sha256()]
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        lines = ("\n".join(t for _, t, _, _ in batch) + "\n").encode()
        raw = [
            analyze(MODEL, "components", lines, ["--news-pos", before, SPLIT, *options]),
            analyze(packed, "components", lines, [EMBED, SPLIT, *options]),
        ]
        for h, data in zip(outputs, raw, strict=True):
            h.update(data)
        for (doc, text, gold, mask), left, right in zip(batch, *[x.splitlines() for x in raw], strict=True):
            arms = [json.loads(x) for x in (left, right)]
            for i, parts in enumerate(arms):
                proposed = partition(text, parts)
                if passages:
                    proposed = {(a, b, coarse(t)) for a, b, t in proposed}
                score = ud.score({(*span, tag) for span, tag in gold.items()}, mask, proposed)
                totals[i].update(score)
                docs[doc][i].update(score)
            for a, b in zip(*arms, strict=True):
                check(dict(a, upos=b["upos"]) == b, "a component changed beyond its tag")
                ref = gold.get((a["start_byte"], a["end_byte"]))
                x, y = a["upos"], b["upos"]
                if passages:
                    x, y = coarse(x), coarse(y)
                if ref and y != ref:
                    errors[y + ">" + ref] += 1
                if x != y:
                    key = "unscored" if ref is None else "fixed" if y == ref else "lost" if x == ref else "still_wrong"
                    changes[x + ">" + y][key] += 1
                    effects[key] += 1
    old, new = totals
    check(new["correct"] - old["correct"] == effects["fixed"] - effects["lost"], "effect count")
    check(new["boundaries"] - new["correct"] == sum(errors.values()), "error count")
    counts = [ud.measurements(t) if treebank else {k: t[k] for k in ("gold", "boundaries", "correct")} for t in totals]
    check(counts[0] == expected, "previous results changed")
    result = dict(before=counts[0], after=counts[1], effects=effects, changes=changes,
                  remaining=dict(errors.most_common()), predictions=[h.hexdigest() for h in outputs])
    if treebank:
        result.update(documents=len(docs), delta95=intervals(docs))
    else:
        result["articles"] = sorted([a["gold"], a["correct"], b["correct"]] for a, b in docs.values())
    return result


def margins(path):
    rows = path.read_text().splitlines(keepends=True)
    records = [line.split() for line in rows if line.startswith("M ")]
    return {a + ">" + b: int(v) for _, a, b, v in records}, [r for r in rows if not r.startswith("M ")]


def main(args):
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    old = read(Path("validation/news-splits/splits.json"))
    pins = read(Path("validation/names/names.json"))
    check(digest(MODEL) == pins["model"] == old["gguf"] and digest(args.archive) == SHA, "changed input")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    passages, _ = source_rows(args.archive)
    panels, sources = prepare(dest, tests, passages)
    check(sources == read(Path("validation/news-pos/news.json"))["sources"], "different training sample")
    before, model, packed = (dest / k for k in ("ar.boundaries", "ar.crossfit", "ar.crossfit.gguf"))
    check(not packed.exists(), "please choose a fresh directory")
    cmd = [BINARY, "train-news-pos", "ar", MODEL, dest / "train.tsv", dest / "dev.tsv", "--boundaries"]
    for bad in (["--boundaries"], ["--crossfit", "--crossfit"], ["--other"]):
        check(subprocess.run([*cmd, *bad], capture_output=True).returncode, "accepted invalid option")
    with before.open("wb") as stream:
        subprocess.run(cmd, stdout=stream, check=True)
    check(digest(before) == old["model"], "legacy training changed")
    with model.open("wb") as stream:
        train = subprocess.run([*cmd, "--crossfit"], stdout=stream, stderr=subprocess.PIPE, text=True, check=True)
    folds = [list(map(int, x.split()[1:])) for x in train.stderr.splitlines() if x.startswith("news-fold ")]
    n = int(next(x.split()[1] for x in train.stderr.splitlines() if x.startswith("news-samples ")))
    check([f for f, _, _ in folds] == list(range(4)) and sum(v for _, _, v in folds) == n
          and all(t + v == n and min(t, v) > 0 for _, t, v in folds), "bad fold coverage")
    base, weights = margins(before)
    chosen, updated = margins(model)
    check(weights == updated and all(k in chosen and chosen[k] <= v for k, v in base.items()), "changed fit")
    subprocess.run([BINARY, "pack-news-pos", "ar", MODEL, model, packed], check=True)
    report = dict(gguf=old["gguf"], baseline=old["model"], model=digest(model), bytes=model.stat().st_size,
                  folds=folds, original=base, selected=chosen, runtime=digest(Path("src/news_pos.cpp")),
                  calibration=digest(Path("src/news_calibration.h")), scorer=digest(Path(__file__)),
                  pack=inspect(MODEL, packed, model))
    output = dest / "crossfit.json"

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    report["seal"] = digest(output)
    print("Selected margins", chosen, flush=True)
    for name in ("dev", "test", "ar_pud", "padt", "classical", "modern"):
        treebank = name in tests
        passage = name in ("classical", "modern")
        if treebank:
            rows = [(r.work, r.text, g, m) for r, g, m in component_rows(tests[name])]
        elif passage:
            rows = [(r.work, r.text, dict(zip(r.spans, r.tags, strict=True)), [])
                    for r in passages if r.work.startswith("CB-") == (name == "classical")]
        else:
            rows = [(doc, text, gold, []) for doc, text, gold in panels[name]]
        arms = [(name, [])]
        if name in ("test", "ar_pud"):
            arms.append(("context" if treebank else "test_context", CONTEXT))
        for key, options in arms:
            result = compare(rows, before, packed, options, old[key]["after"], treebank, passage)
            if not options and name in ("test", "ar_pud"):
                check(result["predictions"][0] == old[name + "_predictions"], "changed baseline JSON")
                raw = ("\n".join(t for _, t, _, _ in rows) + "\n").encode()
                side = analyze(MODEL, "components", raw, ["--news-pos", model, SPLIT])
                check(hashlib.sha256(side).hexdigest() == result["predictions"][1], "embedded output mismatch")
            report[key] = result
            print(key, result["effects"], flush=True)
            save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    main(parser.parse_args())
