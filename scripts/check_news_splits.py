"""Measure compact Arabic boundary repair on original news, UD and passage text."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

from check_news_pack import analyze, inspect
from check_news_pos import (
    BINARY,
    MODEL,
    SHA,
    check,
    component_rows,
    digest,
    partition,
    prepare,
    read,
    source_rows,
    ud,
)
from check_passage_pos import coarse

SPLIT = "--news-splits"
EMBED = "--news-pos=embedded"
CONTEXT = ["--resolve-names=per-loc-org", "--pud-tags=context"]


def intervals(docs):
    rng = random.Random(1701)
    groups = list(docs.values())
    samples = []
    for _ in range(2000):
        batch = rng.choices(groups, k=len(groups))
        arms = [
            2
            * sum(row[i]["correct"] for row in batch)
            / sum(row[i]["gold"] + row[i]["predicted"] for row in batch)
            for i in range(2)
        ]
        samples.append(arms[1] - arms[0])
    samples.sort()
    return [samples[int((len(samples) - 1) * q)] for q in (0.025, 0.975)]


def assess(rows, base, mode, treebank=False, passages=False):
    totals = [Counter(), Counter()]
    effects, tags, issues = Counter(), defaultdict(Counter), Counter()
    docs = defaultdict(lambda: [Counter(), Counter()])
    for start in range(0, len(rows), 512):
        batch = rows[start : start + 512]
        lines = ("\n".join(t for _, t, _, _ in batch) + "\n").encode()
        before = analyze(base, "components", lines, mode)
        after = analyze(base, "components", lines, [SPLIT, *mode])
        for (doc, text, gold, mask), first, second in zip(
            batch, before.splitlines(), after.splitlines(), strict=True
        ):
            arms = [json.loads(v) for v in (first, second)]
            parent = []
            matches = []
            for i, parts in enumerate(arms):
                proposed = partition(text, parts)
                if passages:
                    proposed = {(a, b, coarse(t)) for a, b, t in proposed}
                bounds = {}
                for p in parts:
                    key = p["token"]
                    bounds[key] = (bounds.get(key, (p["start_byte"],))[0], p["end_byte"])
                parent.append(bounds)
                targets = {(*span, tag) for span, tag in gold.items()}
                score = ud.score(targets, mask, proposed)
                totals[i].update(score)
                docs[doc][i].update(score)
                matches.append(({(a, b) for a, b, _ in proposed} & gold.keys(), proposed & targets))
            check(parent[0] == parent[1], "written boundaries changed")
            earlier = {(p["start_byte"], p["end_byte"]): p for p in arms[0]}
            for p in arms[1]:
                span = p["start_byte"], p["end_byte"]
                check(earlier.get(span, p) == p, "changed tag on a common interval")
            for idx, label in enumerate(("span", "tag")):
                for i, key in enumerate(("lost", "gained")):
                    diff = matches[i][idx] - matches[1 - i][idx]
                    effects[label + "_" + key] += len(diff)
                    if idx == 0:
                        for span in diff:
                            tags[gold[span]][key] += 1
            if not treebank:
                for span in gold.keys() - matches[0][0]:
                    a, b = span
                    owner = next(((x, y) for x, y in parent[0].values() if x <= a < b <= y), None)
                    if not owner:
                        issues["cross_parent"] += 1
                    else:
                        x, y = owner
                        ranges = sorted((s, t) for s, t in gold if x <= s < t <= y)
                        full = (
                            ranges[0][0] == x
                            and ranges[-1][1] == y
                            and all(t == u for (_, t), (u, _) in zip(ranges, ranges[1:]))
                        )
                        issues["complete" if full else "partial"] += 1
    for label, metric in (("span", "boundaries"), ("tag", "correct")):
        check(
            totals[1][metric] - totals[0][metric] == effects[label + "_gained"] - effects[label + "_lost"],
            "effect count mismatch",
        )
    if treebank:
        return dict(
            before=ud.measurements(totals[0]),
            after=ud.measurements(totals[1]),
            effects=effects,
            span_tags=tags,
            documents=len(docs),
            delta95=intervals(docs),
        )

    def counts(t):
        return {k: t[k] for k in ("gold", "boundaries", "correct")}

    return dict(
        before=counts(totals[0]),
        after=counts(totals[1]),
        effects=effects,
        span_tags=tags,
        earlier_misses=issues,
        articles=sorted([[counts(a), counts(b)] for a, b in docs.values()], key=lambda x: x[0]["gold"]),
    )


def main(args):
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    old = read(Path("validation/news-pos/news.json"))
    pins = read(Path("validation/names/names.json"))
    check(digest(MODEL) == pins["model"] == old["gguf"] and digest(args.archive) == SHA, "changed input")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    passages, _ = source_rows(args.archive)
    panels, sources = prepare(dest, tests, passages)
    check(sources == old["sources"], "different training sample")
    model = dest / "ar.boundaries"
    packed = dest / "ar.boundaries.gguf"
    check(not packed.exists(), "please choose a fresh directory")
    cmd = [BINARY, "train-news-pos", "ar", MODEL, dest / "train.tsv", dest / "dev.tsv"]
    with model.open("wb") as stream:
        training = subprocess.run(
            [*cmd, "--boundaries"], stdout=stream, stderr=subprocess.PIPE, text=True, check=True
        )
    body = model.read_bytes()
    restored = body.split(b"\nB ", 1)[0].replace(b"news-pos-2", b"news-pos-1", 1) + b"\nEND\n"
    check(hashlib.sha256(restored).hexdigest() == old["model"], "earlier classifier changed")
    legacy = dest / "ar.news-pos"
    legacy.write_bytes(restored)
    fit = next(line for line in training.stderr.splitlines() if line.startswith("news-boundaries "))
    print(fit, flush=True)
    subprocess.run([BINARY, "pack-news-pos", "ar", MODEL, model, packed], check=True)
    output = dest / "splits.json"
    report = dict(
        gguf=old["gguf"],
        pos=old["model"],
        model=digest(model),
        bytes=len(body),
        fit=fit,
        scorer=digest(Path(__file__)),
        runtime=digest(Path("src/news_pos.cpp")),
        projection=digest(Path("src/document.cpp")),
        pack=inspect(MODEL, packed, model),
    )

    def save():
        output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    report["seal"] = digest(output)
    cli = [BINARY, "analyze", "ar", "--model", packed, "--format", "components"]
    text = panels["dev"][0][1]
    for bad in (
        [SPLIT],
        [SPLIT, "--news-pos", legacy],
        [EMBED, SPLIT, "--split-articles"],
        [EMBED, SPLIT, "--learned-splits"],
    ):
        check(subprocess.run([*cli, *bad, text], capture_output=True).returncode, "accepted invalid options")
    lines = (text + "\n").encode()
    off = analyze(packed, "components", lines, [EMBED, SPLIT], dict(os.environ, CRISPNLP_EXTENSIONS="0"))
    check(off == analyze(MODEL, "components", lines, []), "gate changed outputs")
    prior = read(Path("validation/news-pos/pack.json"))
    for name in ("dev", "test", "ar_pud", "padt"):
        treebank = name in tests
        data = (
            [(r.work, r.text, g, m) for r, g, m in component_rows(tests[name])]
            if treebank
            else [(doc, t, g, []) for doc, t, g in panels[name]]
        )
        lines = ("\n".join(t for _, t, _, _ in data) + "\n").encode()
        if name in ("test", "ar_pud"):
            archive = prior["iahlt" if name == "test" else name]
            for label, options in (("news", [EMBED]), ("context", [*CONTEXT, EMBED])):
                plain = analyze(packed, "components", lines, options)
                check(hashlib.sha256(plain).hexdigest() == archive[label], "old output changed")
            separate = analyze(MODEL, "components", lines, ["--news-pos", model, SPLIT])
            check(separate == analyze(packed, "components", lines, [SPLIT, EMBED]), "packed split mismatch")
            report[name + "_predictions"] = hashlib.sha256(separate).hexdigest()
        arms = [(name, [EMBED])]
        if name in ("ar_pud", "test"):
            arms.append(("context" if treebank else "test_context", [*CONTEXT, EMBED]))
        for key, options in arms:
            result = report[key] = assess(data, packed, options, treebank)
            if treebank:
                check(result["before"] == old[key]["selected"], "UD baseline changed")
            else:
                check(result["before"]["correct"] == old[key]["counts"]["after"], "news baseline changed")
            print(key, result["effects"], flush=True)
            save()
    for group in ("classical", "modern"):
        data = [
            (r.work, r.text, dict(zip(r.spans, r.tags, strict=True)), [])
            for r in passages
            if r.work.startswith("CB-") == (group == "classical")
        ]
        report[group] = assess(data, packed, [EMBED], passages=True)
        check(
            report[group]["before"]["correct"] == old["passages"][group]["totals"]["news"],
            "passage baseline changed",
        )
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    main(parser.parse_args())
