"""Measure Arabic name resolution on written tokens with fixed UTF-8 byte alignment."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import subprocess
import sys

import arabic_name_candidates as names
from check_names import ARCHIVE, BINARY, MODEL, check, digest, read, run, ud


def references(panel):
    if panel == "iahlt":
        rows, coverage = names.modern_pos()
        for row in rows:
            row.text = " ".join(row.forms)
            row.spans = ud.align(row.text, row.forms)
            check(row.spans is not None, "unable to align reviewed words")
        return rows, dict(source=names.MODERN_URL, sha256=names.MODERN_SHA, coverage=coverage)
    manifest = ud.MANIFEST if panel == "padt" else ud.SOURCES
    source = read(manifest)[panel]
    pins = source["splits"]["test"]
    rows, _ = ud.dataset(ud.read_pinned(Path("data"), pins)[".conllu"])
    aligned = [row for row in rows if row.spans is not None]
    return aligned, dict(source=source["repository"], revision=source["revision"], pins=pins,
                         excluded_sentences=len(rows)-len(aligned))


def conllu(texts):
    args = [BINARY, "analyze", "ar", "--model", MODEL, "--format", "conllu", "--lines", "--resolve-names"]
    out = subprocess.check_output(args, input=("\n".join(texts)+"\n").encode())
    for line in out.decode().splitlines():
        if line and not line.startswith("#"):
            fields = line.split("\t")
            check(len(fields) == 10, "bad CoNLL-U field count")
            yield fields


def evaluate(panel):
    rows, reference = references(panel)
    totals = [Counter(), Counter()]
    effects = Counter()
    documents = defaultdict(Counter)
    labels = Counter()
    for start in range(0, len(rows), 128):
        batch = rows[start:start+128]
        texts = [row.text for row in batch]
        before = run(texts, "json")
        after = run(texts, "json", "--resolve-names")
        original = run(texts, "components")
        pieces = run(texts, "components", "--resolve-names")
        columns = conllu(texts)
        for row, base, resolved, prior, parts in zip(batch, before, after, original, pieces, strict=True):
            doc = base["native"]
            check(doc == resolved["native"] and doc["text"] == row.text, "native output changed")
            check(base["entities"] == resolved["entities"], "entity analysis changed")
            expected = set()
            for a, b in zip(prior, parts, strict=True):
                if a != b:
                    check(a["upos"] == "X" and dict(a, upos="PROPN") == b, "unexpected component change")
                    expected.add(a["token"])
            matches = {(e["start"], e["end"]) for e in doc["entities"] if e["label"] in ("PER", "LOC")}
            gold = {(*span, tag) for span, tag in zip(row.spans, row.tags, strict=True) if tag is not None}
            masked = [span for span, tag in zip(row.spans, row.tags, strict=True) if tag is None]
            truth = {(a, b): tag for a, b, tag in gold}
            old, new = set(), set()
            for i, (t, a, b) in enumerate(zip(doc["tokens"], base["readings"], resolved["readings"], strict=True)):
                span = t["start"], t["end"]
                native = t["pos"]
                left = a.get("upos", native)
                right = b.get("upos", native)
                check(left == native, "baseline replaced the native POS")
                old.add((*span, left))
                new.add((*span, right))
                fields = next(columns)
                offsets = f'StartByte={span[0]}|EndByte={span[1]}'
                check(fields[1] == t["text"] and fields[3] == (right or "_")
                      and fields[9].split("|SpaceAfter")[0] == offsets, "JSON and CoNLL-U disagree")
                if left == right:
                    check(i not in expected, "surface missed a component name")
                    continue
                check(left == "X" and right == "PROPN" and span in matches and i in expected,
                      "surface change has no supporting component")
                label = truth.get(span)
                labels[label or "unaligned_or_masked"] += 1
                effect = ("fixed" if label == right else "lost" if label == left else
                          "unscored" if label is None else "still_wrong")
                effects[effect] += 1
                if panel == "iahlt":
                    documents[row.work][effect] += 1
            for total, predictions in zip(totals, (old, new), strict=True):
                total.update(ud.score(gold, masked, predictions))
        check(next(columns, None) is None, "extra CoNLL-U token")
    old, new = map(ud.measurements, totals)
    if panel != "iahlt":
        archived = read(ARCHIVE)["treebanks"][panel]["arms"]["released"]["raw"]["surface"]
        check(old == archived, "baseline differs from the archived Q8")
    check(new["correct"]-old["correct"] == effects["fixed"]-effects["lost"], "paired count mismatch")
    report = dict(reference=reference, sentences=len(rows), baseline=old, resolved=new,
                  effects=effects, reference_labels=labels)
    if panel == "iahlt":
        report["by_article"] = [documents[key] for key in sorted({r.work for r in rows})]
    return report


if __name__ == "__main__":
    check(digest(MODEL) == read(Path("validation/names/names.json"))["model"], "wrong Arabic Q8")
    result = dict(model=digest(MODEL), scorer=digest(Path(__file__)), runtime=digest(Path("src/document.cpp")))
    for name in ("iahlt", "ar_pud", "padt"):
        result[name] = evaluate(name)
        print(name, result[name]["effects"], flush=True)
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n")
