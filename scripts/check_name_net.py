"""Fit the optional C++ Arabic name classifier. Keep entity support distinct from POS results."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import arabic_name_candidates as names
from check_component_pos import calibrate, intervals, screen
from check_learned_splits import BINARY, CLITICS, DEV, OUT, check, digest, partition, read, train, ud
from check_names import MODEL, run
from check_surface_names import references

WORK = Path("out/name-net")
NETWORK = WORK / "ar.names"
BASE = ["--resolve-names"]
NEURAL = BASE + ["--name-model", NETWORK]


def source(split, reserve, excluded_docs, budget, work=WORK):
    records, removed = names.source(split)
    rows = list(names.word_rows(records, excluded_docs))
    blocked, overlap = names.screened(rows, reserve)
    kept, seen = [], set()
    for i, row in enumerate(rows):
        if i in blocked or tuple(row.forms) in seen:
            continue
        if any(not w or any(c.isspace() for c in w) for w in row.forms):
            continue
        kept.append(row)
        seen.add(tuple(row.forms))
    sample = names.trimmed(kept, budget)
    sampled = {id(r) for r in sample}
    path = work / (split+".tsv")
    with path.open("w") as stream:
        for row in kept:
            labels = "".join("?" if x is None else str(int(x)) for x in row.tags)
            print(row.work, int(id(row) in sampled), labels, " ".join(row.forms), sep="\t", file=stream)
    return kept, sample, dict(archive=names.NER_PINS[split], reserved=removed, overlap=overlap,
                              documents=len({r.work for r in kept}), rows=len(kept), sampled=len(sample),
                              words=sum(len(r.forms) for r in sample), input=digest(path))


def fit(reserve, work=WORK, *, budget=80000, projectable=False):
    network = work/"ar.names"
    training, _, a = source("train", reserve, set(), budget, work)
    docs = {r.work for r in training}
    val, _, b = source("val", reserve+training, docs, 32000, work)
    print("sampled", a["words"], b["words"], flush=True)
    cmd = [BINARY, "train-name-net", "ar", MODEL, work/"train.tsv", work/"val.tsv"]
    if projectable:
        cmd.append("--projectable")
    with network.open("wb") as stream:
        proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.PIPE, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1000:])
    scores = {}
    counts = None
    for line in proc.stderr.splitlines():
        if line.startswith("name-samples "):
            counts = list(map(int, line.split()[1:]))
        if line.startswith("name-validation "):
            kind, n, used, hits = map(int, line.split()[1:])
            scores[("X", "nominal")[kind]] = dict(eligible=n, accepted=used, inside=hits)
    check(counts and len(scores) == 2, "missing fit diagnostics")
    print("thresholds", scores, flush=True)
    with network.open() as stream:
        check(stream.readline().strip() == "CrispNLP-name-net-1 ar", "missing model")
        thresholds = list(map(float, stream.readline().split()))
    return dict(train=a, val=b, examples=counts[0], held=counts[1], spellings=counts[2],
                validation=scores, thresholds=thresholds, model=digest(network),
                bytes=network.stat().st_size), training+val


def auxiliary(tests):
    learned = read(Path("validation/learned-splits/learned.json"))
    check(train(tests) == learned["training"], "different Arabic splitter")
    dev, _ = screen(DEV, tests, OUT)
    path, info = calibrate("ar", MODEL, CLITICS, dev, OUT)
    check(info["model"] == read(Path("validation/component-pos/ar.json"))["calibration"]["model"],
          "different POS selector")
    return ["--clitic-model", CLITICS, "--learned-splits", "--component-pos", path]


def written(rows, proxy=False, baseline=BASE, candidate=NEURAL):
    totals = [Counter(), Counter()]
    effects = Counter()
    for start in range(0, len(rows), 128):
        batch = rows[start:start+128]
        texts = [" ".join(r.forms) for r in batch]
        before = run(texts, "json", *baseline)
        after = run(texts, "json", *candidate)
        for row, text, doc, result in zip(batch, texts, before, after, strict=True):
            check(doc["native"] == result["native"], "native JSON changed")
            spans = ud.align(text, row.forms)
            truth = dict(zip(spans, row.tags, strict=True))
            gold = {(*span, pos) for span, pos in truth.items() if pos is not None}
            masked = [span for span, pos in truth.items() if pos is None]
            tags = [set(), set()]
            for t, a, b in zip(doc["native"]["tokens"], doc["readings"], result["readings"], strict=True):
                span = (t["start"], t["end"])
                left, right = a.get("upos", t["pos"]), b.get("upos", t["pos"])
                tags[0].add((*span, left))
                tags[1].add((*span, right))
                if left == right:
                    continue
                check(left in ("X", "NOUN") and right == "PROPN", "bad written promotion")
                ref = truth.get(span)
                if ref is None:
                    effects["unscored"] += 1
                elif proxy:
                    effects["inside" if ref else "outside"] += 1
                else:
                    effects["fixed" if ref == right else "lost" if ref == left else "still_wrong"] += 1
            if not proxy:
                for total, predicted in zip(totals, tags, strict=True):
                    total.update(ud.score(gold, masked, predicted))
    if proxy:
        return effects
    base, selected = map(ud.measurements, totals)
    check(base == read(Path("validation/surface-names/surface.json"))["iahlt"]["resolved"], "IAHLT changed")
    return dict(baseline=base, selected=selected, effects=effects)


def evaluate(text, options, previous):
    rows, _ = ud.dataset(text)
    groups = ud.ud_groups(text, rows)
    panel = [(r, g) for r, g in zip(rows, groups, strict=True) if r.spans is not None]
    totals = [Counter(), Counter()]
    effects, changes, docs = Counter(), defaultdict(Counter), defaultdict(Counter)
    for start in range(0, len(panel), 160):
        batch = panel[start:start+160]
        texts = [row.text for row, _ in batch]
        before = run(texts, "components", *BASE, *options)
        after = run(texts, "components", *NEURAL, *options)
        for (row, group), a, b in zip(batch, before, after, strict=True):
            gold, masked = {}, []
            for (x, y), pieces in zip(row.spans, group, strict=True):
                if not pieces:
                    masked.append((x, y))
                else:
                    gold.update(ud.wiki.component_offsets(x, pieces))
            labels = {(*span, pos) for span, pos in gold.items()}
            for total, parts in zip(totals, (a, b), strict=True):
                counts = ud.score(labels, masked, partition(row.text, parts))
                total.update(counts)
                if parts is a:
                    docs[row.work][0] += counts["gold"]+counts["predicted"]
            for old, new in zip(a, b, strict=True):
                if old == new:
                    continue
                check(old["upos"] != "ADJ" and dict(old, upos="PROPN") == new,
                      "changed adjective, boundaries or unsupported tag")
                pos = gold.get((old["start_byte"], old["end_byte"]))
                effect = ("unscored" if pos is None else "fixed" if pos == "PROPN" else
                          "lost" if pos == old["upos"] else "still_wrong")
                docs[row.work][1] += int(effect == "fixed")-int(effect == "lost")
                effects[effect] += 1
                changes[old["upos"]][effect] += 1
    base, selected = map(ud.measurements, totals)
    check(base == previous, "archived baseline changed")
    check(selected["correct"]-base["correct"] == effects["fixed"]-effects["lost"], "effect count mismatch")
    return dict(baseline=base, selected=selected, effects=effects, by_tag=changes,
                paired_delta_95=intervals(docs), documents=len(set(docs)-{None}))


def main(output):
    WORK.mkdir(exist_ok=True, parents=True)
    previous = read(Path("validation/names/names.json"))
    check(digest(MODEL) == previous["model"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), previous[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    modern, info = references("iahlt")
    reserve = modern + [r for k in tests for r in references(k)[0]]
    report = dict(scorer=digest(Path(__file__)), runtime=digest(Path("src/name_net.cpp")),
                  projection=digest(Path("src/document.cpp")), gguf=digest(MODEL))
    def save():
        output.write_text(json.dumps(report, indent=2)+"\n")
    with ThreadPoolExecutor(2) as pool:
        extra = pool.submit(auxiliary, tests)
        report["fit"], earlier = fit(reserve)
        save()
        _, sample, stats = source("test", reserve+earlier, {r.work for r in earlier}, 20000)
        report["proxy"] = dict(source=stats, effects=written(sample, True))
        report["reviewed"] = dict(reference=info, **written(modern))
        save()
        for key in ("ar_pud", "padt"):
            report[key] = evaluate(tests[key], [], previous[key]["resolved"])
            print(key, report[key]["effects"], flush=True)
            save()
        baseline = read(Path("validation/component-pos/ar.json"))["ar_pud"]["selected"]
        report["learned"] = evaluate(tests["ar_pud"], extra.result(), baseline)
        save()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
