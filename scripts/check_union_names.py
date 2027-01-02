"""Combine the original noun classifier with one or both Arabic X classifiers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from check_name_net import BASE, BINARY, MODEL, check, digest, fit, names, read, run, source, ud, written
from check_name_pair import HEADER, build
from check_projectable_names import auxiliary, partition, passage_pair
from check_pud_tags import compare, component_rows, written_rows
from export_name_net import validate

UNION = b"CrispNLP-name-union-1 ar\n"


def train_extra(work):
    reserve = [r for part in partition().values() for r in part]
    names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
    work.mkdir(parents=True, exist_ok=True)
    stats, _ = fit(reserve, work, budget=240000, projectable=True)
    prior = read(Path("validation/projectable-names/projectable.json"))
    check(stats == prior["fits"]["X"]["records"]["240000"], "scaled X network changed")


def verify(dest, pair, hybrid, union, sample):
    tokens = changes = 0
    for start in range(0, len(sample), 128):
        texts = [" ".join(r.forms) for r in sample[start:start+128]]
        streams = [run(texts, "json", *flags) for flags in (pair, hybrid, union)]
        for a, b, c in zip(*streams, strict=True):
            check(a["native"] == b["native"] == c["native"], "native output changed")
            for t, x, y, z in zip(a["native"]["tokens"], a["readings"], b["readings"], c["readings"], strict=True):
                left, right, actual = [r.get("upos", t["pos"]) for r in (x, y, z)]
                if left != right:
                    check(t["pos"] == "X" and {left, right} == {"X", "PROPN"}, "changed another tag")
                    changes += 1
                check(actual == (left if left == right else "PROPN"), "wrong union")
                tokens += 1
    check(changes > 0, "no disagreement to test")
    bad = dest/"bad.names"
    data = union[-1].read_bytes()
    try:
        for content in (UNION, UNION+HEADER, UNION+pair[-1].read_bytes()[len(HEADER):], data[:-10], data+b"!"):
            bad.write_bytes(content)
            cmd = [BINARY, "analyze", "ar", "--model", MODEL, *BASE, "--name-model", bad, "مرحبا"]
            check(subprocess.run(cmd, capture_output=True).returncode, "accepted invalid union")
    finally:
        bad.unlink(missing_ok=True)
    return dict(tokens=tokens, disagreements=changes)


def main(args):
    dest = args.dest
    work = dest/"extra"
    if args.train_extra:
        return train_extra(work)
    prior = read(Path("validation/name-pair/pair.json"))
    pins = read(Path("validation/names/names.json"))
    scaled = read(Path("validation/projectable-names/projectable.json"))
    check(digest(MODEL) == pins["model"] == prior["gguf"] == scaled["gguf"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    rows = partition()
    reserve = [r for part in rows.values() for r in part]
    dest.mkdir(exist_ok=True, parents=True)
    report = dict(gguf=prior["gguf"], scorer=digest(Path(__file__)), runtime=digest(Path("src/name_net.cpp")),
                  projection=digest(Path("src/document.cpp")), original=prior["model"])

    def save():
        (dest/"union.json").write_text(json.dumps(report, indent=2)+"\n")

    with ThreadPoolExecutor(2) as pool:
        larger = pool.submit(subprocess.run, [sys.executable, __file__, dest, "--train-extra"], check=True)
        learned = pool.submit(auxiliary, tests) if args.extended else None
        pair, rebuilt = build(dest, reserve)
        check(rebuilt["model"] == prior["model"], "original pair changed")
        larger.result()
        extra = work/"ar.names"
        check(digest(extra) == scaled["fits"]["X"]["records"]["240000"]["model"], "wrong X weights")
        data = pair[-1].read_bytes()[len(HEADER):]
        noun = data[:read(Path("validation/name-net/names.json"))["fit"]["bytes"]]
        hybrid = [*BASE, "--name-model", dest/"ar.hybrid.names"]
        union = [*BASE, "--name-model", dest/"ar.union.names"]
        hybrid[-1].write_bytes(HEADER+noun+extra.read_bytes())
        union[-1].write_bytes(UNION+data+extra.read_bytes())
        for label, flags in (("hybrid", hybrid), ("union", union)):
            report[label] = dict(model=digest(flags[-1]), size=flags[-1].stat().st_size, checks=validate(flags, BASE))
        save()

        names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
        train, _, _ = source("train", reserve, set(), 80000, work)
        val, _, _ = source("val", reserve+train, {r.work for r in train}, 32000, work)
        _, sample, stats = source("test", reserve+train+val, {r.work for r in train+val}, 20000, work)
        check(stats == prior["proxy"]["source"], "different entity test sample")
        report["agreement"] = verify(dest, pair, hybrid, union, sample)
        report["additional"] = written(sample, True, pair, union)
        save()
        panels = {k: component_rows(v) for k, v in tests.items()}

        def score(key, data, ref, flags, options=(), surface=False):
            changes = {"X>PROPN"}
            if options:
                changes.update(("ADJ>PROPN", "NOUN>DET", "NOUN>PROPN", "ADV>PROPN"))
            if flags == hybrid:
                changes |= {">".join(reversed(t.split(">"))) for t in changes}
            result = report[key] = compare(data, ref, [*pair, *options], surface,
                                           alternative=[*flags, *options], allowed=changes)
            print(key, result["effects"], flush=True)
            save()

        for k in panels:
            score(k, panels[k], prior[k]["selected"], union)
        score("reviewed", list(written_rows(rows["iahlt"])), prior["reviewed"]["selected"], union, surface=True)
        report["passages"] = passage_pair(args.archive, pair, union)
        save()
        if learned:
            previous = read(Path("validation/nominal-context/extended.json"))["ar_pud_learned"]["selected"]
            options = ["--pud-tags=context", *learned.result()]
            score("hybrid_learned", panels["ar_pud"], previous, hybrid, options)
            score("union_learned", panels["ar_pud"], previous, union, options)
            org = ["--resolve-names=per-loc-org", *union[1:]]
            score("with_org", panels["ar_pud"], previous, org, options)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    parser.add_argument("--train-extra", action="store_true")
    parser.add_argument("--extended", action="store_true")
    main(parser.parse_args())
