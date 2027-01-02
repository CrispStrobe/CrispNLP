"""Measure standalone Arabic contextual readings at fixed UTF-8 word and component intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from check_names import MODEL, check, digest, read, ud
from check_pud_tags import compare, component_rows, written_rows
from check_surface_names import references

FLAG = "--pud-tags=context"
ALLOWED = {"ADJ>NOUN", "NOUN>ADV", "ADJ>ADV", "AUX>VERB"}


def passage_scores(archive, flags, flag, prior_key):
    from arabic_passage_audit import SHA, source_rows
    from check_passage_pos import evaluate
    check(digest(archive) == SHA, "wrong passage archive")
    rows, _ = source_rows(archive)
    prior = read(Path("validation/passage-pos/paired-passages.json"))
    scores = dict(archive=SHA)
    for fmt in ("components", "json"):
        arms = dict(native=flags, context=[*flags, flag])
        groups = scores[fmt] = evaluate(rows, fmt, arms)
        for group, result in groups.items():
            previous = prior[fmt][group]["by_text"]
            check(result["by_text"].keys() == previous.keys(), "different text IDs")
            for name, old in previous.items():
                current = result["by_text"][name]
                check(current["native"] == old[prior_key] and current["matched"] == old["matched"]
                      and current["references"] == old["references"], "different passage baseline")
    return scores


def main(args):
    general = read(Path("validation/pud-tags/general.json"))
    names = read(Path("validation/name-pair/org.json"))
    paired = read(Path("validation/name-pair/pair.json"))
    selector = read(Path("validation/pud-tags/extended.json"))
    pins = read(Path("validation/names/names.json"))
    check(digest(MODEL) == pins["model"] == general["gguf"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    panels = {k: component_rows(v) for k, v in tests.items()}
    rows = {k: references(k)[0] for k in ("iahlt", *tests)}
    report = dict(gguf=general["gguf"], scorer=digest(Path(__file__)), runtime=digest(Path("src/document.cpp")))

    def save():
        args.output.write_text(json.dumps(report, indent=2)+"\n")

    def score(key, data, ref, flags, written=False):
        before = [*flags, "--pud-tags"]
        result = report[key] = compare(data, ref, before, written, alternative=[*flags, FLAG], allowed=ALLOWED)
        print(key, result["effects"], flush=True)
        save()

    if args.extended:
        from check_name_net import auxiliary
        from check_name_pair import build
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(auxiliary, tests)
            dest = Path("out/name-pair")
            dest.mkdir(exist_ok=True, parents=True)
            pair, rebuilt = build(dest, [r for part in rows.values() for r in part])
            check(rebuilt["model"] == paired["model"], "name pair changed")
            report["name_model"] = rebuilt["model"]
            learned = future.result()
        score("ar_pud_learned", panels["ar_pud"], paired["learned"]["selected"], pair+learned)
        score("padt_learned", panels["padt"], selector["padt_learned"]["selected"], learned)
        if args.archive:
            report["pair_passages"] = passage_scores(args.archive, pair, "--nominal-context", "pair")
            save()
        return
    for k in tests:
        score(k, panels[k], general[k]["selected"], [])
    for k in rows:
        key = k+"_written"
        score(key, list(written_rows(rows[k])), general[key]["selected"], [], True)
    flags = ["--resolve-names=per-loc-org"]
    score("standalone", panels["ar_pud"], names["ar_pud_pud_tags"]["selected"], flags)
    score("standalone_written", list(written_rows(rows["ar_pud"])), names["ar_pud_written_pud_tags"]["selected"],
          flags, True)
    for k in tests:
        report[k+"_independent"] = compare(panels[k], general[k]["baseline"], alternative=["--nominal-context"],
                                             allowed=ALLOWED-{"AUX>VERB"})
        save()
    report["iahlt_independent"] = compare(list(written_rows(rows["iahlt"])), general["iahlt_written"]["baseline"],
                                           written=True, alternative=["--nominal-context"], allowed=ALLOWED-{"AUX>VERB"})
    save()
    if args.archive:
        report["passages"] = passage_scores(args.archive, ["--resolve-names", "--pud-tags"], FLAG, "both")
        report["independent_passages"] = passage_scores(args.archive, ["--resolve-names"], "--nominal-context", "names")
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--archive", type=Path)
    main(parser.parse_args())
