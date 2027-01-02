"""Fit Arabic name thresholds on deployable proposals and evaluate the frozen choices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from check_name_net import BASE, MODEL, auxiliary, check, digest, fit, names, read, references, run, source, ud
from check_name_pair import HEADER
from check_passage_pos import evaluate
from arabic_passage_audit import SHA, source_rows
from check_pud_tags import compare, component_rows, written_rows
from export_name_net import validate

BUDGETS = (80000, 240000)
CONTEXT = "--pud-tags=context"


def partition():
    return {k: references(k)[0] for k in ("iahlt", "ar_pud", "padt")}


def fit_one(dest, kind):
    if kind == "X":
        names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
    prior = (read(Path("validation/name-pair/pair.json"))["broader"] if kind == "X" else
             read(Path("validation/name-net/names.json"))["fit"])
    reserve = [r for part in partition().values() for r in part]
    out = dest/kind
    out.mkdir(exist_ok=True, parents=True)
    records = {}
    for budget in BUDGETS:
        work = out/str(budget)
        work.mkdir(exist_ok=True)
        record, _ = fit(reserve, work, budget=budget, projectable=True)
        check(record["val"] == prior["val"], "different validation sample")
        if budget == BUDGETS[0]:
            # Recover the exact prior file from the recalibrated one by restoring only line 2.
            head, _, rest = (work/"ar.names").read_bytes().split(b"\n", 2)
            line = " ".join(format(v, ".9g") for v in prior["thresholds"]).encode()
            original = out/"original.names"
            original.write_bytes(b"\n".join((head, line, rest)))
            check(digest(original) == prior["model"] and record["train"] == prior["train"],
                  "initial fit changed beyond its thresholds")
        records[str(budget)] = record
        (out/"fits.json").write_text(json.dumps(records, indent=2)+"\n")
    # Maximize validated positives per route at the trainer's fixed 85% threshold.
    def key(budget):
        stats = records[budget]["validation"][kind]
        return stats["inside"], -stats["accepted"], -int(budget)
    selected = max(records, key=key)
    (out/"choice.json").write_text(json.dumps(dict(records=records, selected=selected), indent=2)+"\n")


def main(args):
    dest = args.dest
    if args.fit:
        return fit_one(dest, args.fit)
    prior = read(Path("validation/name-pair/pair.json"))
    pins = read(Path("validation/names/names.json"))
    check(digest(MODEL) == pins["model"] == prior["gguf"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    rows = partition()
    dest.mkdir(exist_ok=True, parents=True)
    report = dict(gguf=prior["gguf"], scorer=digest(Path(__file__)), trainer=digest(Path("src/name_net.cpp")),
                  projection=digest(Path("src/document.cpp")))
    output = dest/"projectable.json"

    def save():
        output.write_text(json.dumps(report, indent=2)+"\n")

    kinds = ("nominal", "X")
    with ThreadPoolExecutor(3) as pool:
        future = pool.submit(auxiliary, tests) if args.extended else None
        jobs = [pool.submit(subprocess.run, [sys.executable, __file__, dest, "--fit", k], check=True) for k in kinds]
        for task in jobs:
            task.result()
        fits = report["fits"] = {k: read(dest/k/"choice.json") for k in kinds}

        def assemble(name, budgets):
            contents = []
            for kind, budget in zip(kinds, budgets, strict=True):
                path = dest/kind
                if budget is None:
                    contents.append((path/"original.names").read_bytes())
                else:
                    model = path/str(budget)/"ar.names"
                    check(digest(model) == fits[kind]["records"][str(budget)]["model"], "network changed")
                    contents.append(model.read_bytes())
            model = dest/(name+".names")
            model.write_bytes(HEADER+b"".join(contents))
            report[name] = dict(model=digest(model), size=model.stat().st_size)
            return [*BASE, "--name-model", model]

        original = assemble("original", [None]*2)
        check(report["original"]["model"] == prior["model"], "prior pair changed")
        small = assemble("small", [BUDGETS[0]]*2)
        large = assemble("large", [BUDGETS[1]]*2)
        chosen = assemble("chosen", [fits[k]["selected"] for k in kinds])
        save()
        report["seal"] = digest(output)
        report["checks"] = validate(chosen, BASE)
        panels = {k: component_rows(v) for k, v in tests.items()}

        # A selected pair can be identical to one of the two training budgets.
        cache = {}

        def score(key, data, ref, candidate, extra=(), surface=False):
            fingerprint = id(data), tuple(extra), surface, digest(candidate[-1])
            if fingerprint in cache:
                report[key] = report[cache[fingerprint]]
                save()
                return
            changes = {"X", "NOUN"}
            if CONTEXT in extra:
                changes.update(("DET", "ADV"))
            if "--component-pos" in extra:
                changes.add("ADJ")
            allowed = {pair for t in changes for pair in (t+">PROPN", "PROPN>"+t)}
            allowed.update(("NOUN>DET", "DET>NOUN"))
            result = report[key] = compare(data, ref, [*original, *extra], surface,
                                           alternative=[*candidate, *extra], allowed=allowed)
            cache[fingerprint] = key
            print(key, result["effects"], flush=True)
            save()

        for label, candidate in (("small", small), ("large", large), ("chosen", chosen)):
            score(label+"_pud", panels["ar_pud"], prior["ar_pud"]["selected"], candidate)
        score("padt", panels["padt"], prior["padt"]["selected"], chosen)
        reviewed = list(written_rows(rows["iahlt"]))
        score("reviewed", reviewed, prior["reviewed"]["selected"], chosen, surface=True)
        report["passages"] = passage_pair(args.archive, original, chosen)
        report["proxy"] = mention_test(dest, rows, original, chosen)
        save()
        if future:
            previous = read(Path("validation/nominal-context/extended.json"))["ar_pud_learned"]["selected"]
            extra = [CONTEXT, *future.result()]
            score("learned", panels["ar_pud"], previous, chosen, extra)
            score("recalibrated", panels["ar_pud"], previous, small, extra)
            score("scaled", panels["ar_pud"], previous, large, extra)


def passage_pair(archive, original, chosen):
    check(digest(archive) == SHA, "wrong passage archive")
    rows, _ = source_rows(archive)
    prior = read(Path("validation/passage-pos/paired-passages.json"))
    scores = dict(archive=SHA)
    for fmt in ("components", "json"):
        groups = scores[fmt] = evaluate(rows, fmt, dict(native=original, chosen=chosen))
        for group, result in groups.items():
            previous = prior[fmt][group]["by_text"]
            check(result["by_text"].keys() == previous.keys(), "different texts")
            for name, old in previous.items():
                current = result["by_text"][name]
                check(current["native"] == old["pair"] and current["matched"] == old["matched"]
                      and current["references"] == old["references"], "different passage baseline")
    return scores


def mention_test(dest, rows, original, chosen):
    from collections import Counter
    reserve = [r for part in rows.values() for r in part]
    results = {}
    saved = names.NAME_TYPES.copy()
    try:
        for tag in ("NOUN", "X"):
            if tag == "X":
                names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
            train, _, _ = source("train", reserve, set(), 80000, dest)
            val, _, _ = source("val", reserve+train, {r.work for r in train}, 32000, dest)
            _, sample, stats = source("test", reserve+train+val, {r.work for r in train+val}, 20000, dest)
            results[tag] = dict(source=stats)
            texts = [" ".join(r.forms) for r in sample]
            for label, flags in (("original", original), ("chosen", chosen)):
                counts = results[tag][label] = Counter()
                for r, text, doc in zip(sample, texts, run(texts, "json", *flags), strict=True):
                    gold = dict(zip(ud.align(text, r.forms), r.tags, strict=True))
                    covered = {(e["start"], e["end"]) for e in doc["native"]["entities"]
                               if e["label"] in ("PER", "LOC")}
                    for t, reading in zip(doc["native"]["tokens"], doc["readings"], strict=True):
                        span = t["start"], t["end"]
                        if t["pos"] != tag or reading.get("upos") != "PROPN" or (tag == "X" and span in covered):
                            continue
                        ref = gold.get(span)
                        counts["masked" if ref is None else "inside" if ref else "outside"] += 1
    finally:
        names.NAME_TYPES = saved
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    parser.add_argument("--fit", choices=["nominal", "X"])
    parser.add_argument("--extended", action="store_true")
    main(parser.parse_args())
