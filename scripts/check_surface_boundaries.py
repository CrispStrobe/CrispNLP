"""Audit where native Arabic tokens disagree with the fixed written-word reference."""
from collections import Counter
import json
from pathlib import Path
import sys

from check_names import MODEL, check, digest, read, run, ud
from check_surface_names import references


def evaluate(panel, archived):
    rows, reference = references(panel)
    check(reference == archived["reference"], "reference changed")
    scores = {key: Counter() for key in ("written", "components", "components_with_names")}
    misses, gains, losses = Counter(), Counter(), Counter()
    for start in range(0, len(rows), 128):
        batch = rows[start:start+128]
        texts = [row.text for row in batch]
        docs = run(texts, "native")
        parts = run(texts, "components")
        named = run(texts, "components", "--resolve-names")
        for row, doc, raw, resolved in zip(batch, docs, parts, named, strict=True):
            check(row.text == doc["text"], "text changed")
            gold = {(*span, tag) for span, tag in zip(row.spans, row.tags, strict=True) if tag is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            words = {(t["start"], t["end"], t["pos"]) for t in doc["tokens"]}
            pieces = {(t["start_byte"], t["end_byte"], t["upos"]) for t in raw}
            names = {(t["start_byte"], t["end_byte"], t["upos"]) for t in resolved}
            for key, output in (("written", words), ("components", pieces), ("components_with_names", names)):
                scores[key].update(ud.score(gold, masked, output))
            spans = {(a, b) for a, b, _ in words}
            split = {(a, b) for a, b, _ in pieces}
            check(split == {(a, b) for a, b, _ in names}, "name resolution changed boundaries")
            for a, b, tag in gold:
                if (a, b) in spans:
                    if (a, b) not in split:
                        losses[tag] += 1
                    continue
                if (a, b) in split:
                    gains[tag] += 1
                overlaps = [(i, j) for i, j in spans if i < b and j > a]
                if not overlaps:
                    misses["uncovered"] += 1
                elif len(overlaps) == 1 and overlaps[0][0] <= a and overlaps[0][1] >= b:
                    misses["inside_larger_token"] += 1
                elif all(a <= i and j <= b for i, j in overlaps):
                    misses["fragmented"] += 1
                else:
                    misses["partial_overlap"] += 1
    results = {key: ud.measurements(value) for key, value in scores.items()}
    check(results["written"] == archived["baseline"], "written baseline changed")
    check(sum(misses.values()) == scores["written"]["gold"]-scores["written"]["boundaries"],
          "missing boundary balance")
    check(sum(gains.values())-sum(losses.values()) ==
          scores["components"]["boundaries"]-scores["written"]["boundaries"], "component balance")
    return dict(scores=results, missing_written_spans=misses, recovered_by_tag=gains, lost_by_tag=losses)


if __name__ == "__main__":
    path = Path("validation/surface-names/surface.json")
    archived = read(path)
    check(archived["model"] == digest(MODEL), "wrong model")
    report = dict(scorer=digest(Path(__file__)), baseline=digest(path))
    for panel in ("ar_pud", "padt", "iahlt"):
        report[panel] = evaluate(panel, archived[panel])
        print(panel, report[panel]["missing_written_spans"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
