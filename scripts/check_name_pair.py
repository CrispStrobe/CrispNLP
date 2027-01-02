"""Reproduce the original Arabic classifier, fit a second one for X, and check the combined model."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import gzip
import json
import subprocess

from check_name_net import BASE, BINARY, MODEL, NEURAL, WORK, NETWORK, auxiliary, check, digest, fit
from check_name_net import names, read, references, source, ud, written
from check_pud_tags import compare, component_rows, written_rows
from export_name_net import validate

HEADER = b"CrispNLP-name-pair-1 ar\n"


def build(dest, reserve):
    WORK.mkdir(exist_ok=True, parents=True)
    broad = WORK/"organizations"
    broad.mkdir(exist_ok=True)
    first, original = fit(reserve)
    check(first == read(Path("validation/name-net/names.json"))["fit"], "original classifier changed")
    prior = names.NAME_TYPES.copy()
    try:
        names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
        second, earlier = fit(reserve, broad)
        check([(r.work, r.forms) for r in earlier] == [(r.work, r.forms) for r in original],
              "different sentences between fits")
        check(second["thresholds"][0] <= 1, "no supported X decisions")
        _, sample, stats = source("test", reserve+earlier, {r.work for r in earlier}, 20000, broad)
    finally:
        names.NAME_TYPES = prior
    path = dest/"ar.pair.names"
    path.write_bytes(HEADER+NETWORK.read_bytes()+(broad/"ar.names").read_bytes())
    packed = dest/"ar.pair.names.gz"
    with packed.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as data:
        data.write(path.read_bytes())
    check(gzip.decompress(packed.read_bytes()) == path.read_bytes(), "gzip mismatch")
    pair = [*BASE, "--name-model", path]
    report = dict(gguf=digest(MODEL), scorer=digest(Path(__file__)), runtime=digest(Path("src/name_net.cpp")),
                  projection=digest(Path("src/document.cpp")), nominal=first["model"], broader=second,
                  model=digest(path), bytes=path.stat().st_size, gzip=digest(packed), compressed=packed.stat().st_size)
    # Reject incomplete and nested pairs as well as extraneous bytes.
    broken = broad/"bad.names"
    try:
        for bad in (HEADER+NETWORK.read_bytes(), HEADER+HEADER, path.read_bytes()[:-10], path.read_bytes()+b"!"):
            broken.write_bytes(bad)
            args = [BINARY, "analyze", "ar", "--model", MODEL, *BASE, "--name-model", broken, "مرحبا"]
            check(subprocess.run(args, capture_output=True).returncode, "accepted invalid pair")
    finally:
        broken.unlink(missing_ok=True)
    report["checks"] = validate(pair, NEURAL)
    report["org_checks"] = validate(["--resolve-names=per-loc-org"], BASE)
    report["proxy"] = dict(source=stats, effects=written(sample, True, NEURAL, pair))
    report["org_proxy"] = written(sample, True, BASE, ["--resolve-names=per-loc-org"])
    return pair, report


def main(args):
    prior = read(Path("validation/name-net/names.json"))
    check(prior["gguf"] == digest(MODEL), "wrong Arabic Q8")
    pud = read(Path("validation/pud-tags/extended.json"))
    pins = read(Path("validation/names/names.json"))
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    rows = {k: references(k)[0] for k in ("iahlt", *tests)}
    args.dest.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(auxiliary, tests) if args.extended else None
        pair, report = build(args.dest, [r for part in rows.values() for r in part])
        def save():
            (args.dest/"pair.json").write_text(json.dumps(report, indent=2)+"\n")
        save()
        if not args.extended:
            return

        def score(key, data, baseline, options, surface=False):
            allowed = {"X>PROPN"}
            if "--pud-tags" in options:
                allowed.add("NOUN>DET")  # a preceding quantifier now has a nominal complement
            if "--component-pos" in options:
                # The calibrated selector can turn native X into ADJ, but preserves an earlier PROPN.
                allowed.add("ADJ>PROPN")
            report[key] = compare(data, baseline, NEURAL+options, surface, alternative=pair+options,
                                  allowed=allowed)
            print(key, report[key]["effects"], flush=True)
            save()

        score("reviewed", list(written_rows(rows["iahlt"])), prior["reviewed"]["selected"], [], True)
        panels = {k: component_rows(v) for k, v in tests.items()}
        for k in tests:
            score(k, panels[k], prior[k]["selected"], [])
        score("pud_tags", panels["ar_pud"], pud["ar_pud_names"]["selected"], ["--pud-tags"])
        score("learned", panels["ar_pud"], pud["ar_pud_learned"]["selected"], ["--pud-tags", *future.result()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extended", action="store_true")
    main(parser.parse_args())
