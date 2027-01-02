"""Measure the optional Arabic tag convention on fixed written and component intervals."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json

from check_component_pos import intervals
from check_learned_splits import partition
from check_names import MODEL, check, digest, read, run, ud
from check_surface_names import references

PAIRS = {"DET>PRON", "NOUN>DET", "VERB>AUX", "AUX>PART"}


def surface(doc):
    return [dict(start_byte=t["start"], end_byte=t["end"], text=t["text"], token=i,
                 upos=r.get("upos", t["pos"]))
            for i, (t, r) in enumerate(zip(doc["native"]["tokens"], doc["readings"], strict=True))]


def component_rows(text):
    rows, _ = ud.dataset(text)
    groups = ud.ud_groups(text, rows)
    panel = []
    for row, group in zip(rows, groups, strict=True):
        if row.spans is None:
            continue
        truth, masked = {}, []
        for (x, y), pieces in zip(row.spans, group, strict=True):
            if pieces:
                truth.update(ud.wiki.component_offsets(x, pieces))
            else:
                masked.append((x, y))
        panel.append((row, truth, masked))
    return panel


def written_rows(rows):
    for row in rows:
        truth = dict(zip(row.spans, row.tags, strict=True))
        yield row, {k: v for k, v in truth.items() if v is not None}, [k for k, v in truth.items() if v is None]


def compare(panel, archived, flags=(), written=False, *, alternative=None, allowed=PAIRS):
    totals = [Counter(), Counter()]
    effects = Counter()
    pairs, documents, remaining = defaultdict(Counter), defaultdict(Counter), Counter()
    fmt = "json" if written else "components"
    for start in range(0, len(panel), 128):
        batch = panel[start:start+128]
        texts = [row.text for row, _, _ in batch]
        before = run(texts, fmt, *flags)
        after = run(texts, fmt, *([*flags, "--pud-tags"] if alternative is None else alternative))
        for (row, gold, masked), left, right in zip(batch, before, after, strict=True):
            if written:
                check(left["native"] == right["native"] and left["entities"] == right["entities"],
                      "native document or entities changed")
                left, right = surface(left), surface(right)
            labels = {(*span, tag) for span, tag in gold.items()}
            for total, parts in zip(totals, (left, right), strict=True):
                counts = ud.score(labels, masked, partition(row.text, parts))
                total.update(counts)
                if parts is left:
                    documents[row.work][0] += counts["gold"]+counts["predicted"]
            for a, b in zip(left, right, strict=True):
                ref = gold.get((a["start_byte"], a["end_byte"]))
                if ref is not None and ref != b["upos"]:
                    remaining[b["upos"]+">"+ref] += 1
                if a == b:
                    continue
                pair = a["upos"]+">"+b["upos"]
                check(pair in allowed and dict(a, upos=b["upos"]) == b, "unsupported change")
                result = ("unscored" if ref is None else "fixed" if ref == b["upos"] else
                          "lost" if ref == a["upos"] else "still_wrong")
                effects[result] += 1
                pairs[pair][result] += 1
                documents[row.work][1] += int(result == "fixed")-int(result == "lost")
    base, selected = map(ud.measurements, totals)
    check(base == archived, "baseline differs from archive")
    check(selected["correct"]-base["correct"] == effects["fixed"]-effects["lost"], "paired count mismatch")
    check(sum(remaining.values()) == selected["boundaries"]-selected["correct"], "unaccounted POS error")
    return dict(sentences=len(panel), baseline=base, selected=selected, effects=effects, by_tag=pairs,
                documents=len(set(documents)-{None}), paired_delta_95=intervals(documents),
                remaining=dict(remaining.most_common(12)))


def main(dest, extended):
    previous = read(Path("validation/names/names.json"))
    surface_scores = read(Path("validation/surface-names/surface.json"))
    check(digest(MODEL) == previous["model"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), previous[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    report = dict(gguf=digest(MODEL), scorer=digest(Path(__file__)), runtime=digest(Path("src/document.cpp")))
    panels = {k: component_rows(v) for k, v in tests.items()}
    rows = {k: references(k)[0] for k in ("iahlt", *tests)}

    def score(key, *args):
        result = report[key] = compare(*args)
        print(key, result["effects"], flush=True)
        dest.write_text(json.dumps(report, indent=2)+"\n")

    if not extended:
        for k in tests:
            score(k, panels[k], previous[k]["baseline"])
        for k in rows:
            score(k+"_written", list(written_rows(rows[k])), surface_scores[k]["baseline"], (), True)
        return
    from check_name_net import WORK, NEURAL, auxiliary, fit
    names = read(Path("validation/name-net/names.json"))
    selector = read(Path("validation/component-pos/ar.json"))
    WORK.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(auxiliary, tests)
        trained, _ = fit([r for group in rows.values() for r in group])
        check(trained == names["fit"], "name classifier changed")
        report["name_model"] = trained["model"]
        score("ar_pud_names", panels["ar_pud"], names["ar_pud"]["selected"], NEURAL)
        learned = future.result()
        score("ar_pud_learned", panels["ar_pud"], names["learned"]["selected"], NEURAL+learned)
        score("padt_learned", panels["padt"], selector["padt"]["selected"], learned)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    main(args.dest, args.extended)
