"""Choose compact name rules on screened IAHLT validation mentions without POS labels."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

from check_name_net import MODEL, check, digest, names, read, references, run, source, ud


def proposals(doc):
    entities = {(e["start"], e["end"]): e["label"] for e in doc["entities"]}
    tokens = doc["tokens"]
    labels = [entities.get((w["start"], w["end"])) for w in tokens]
    for begin, end in doc["sentences"]:
        for i in range(begin, end):
            t = tokens[i]
            tag, label = t["pos"], labels[i]
            if tag not in ("NOUN", "X") or len(t.get("segments", [])) > 1:
                continue
            word = t["text"]
            if len(word) < 3 or not all("ء" <= c <= "غ" or "ف" <= c <= "ي" for c in word):
                continue
            left = labels[i-1] if i > begin else None
            right = labels[i+1] if i+1 < end else None
            adjacent = left or right
            person = "PER" in (left, right)
            bare = not word.startswith("ال")
            if tag == "NOUN":
                if label not in ("PER", "LOC"):
                    continue
                groups = dict(any=True, person=label == "PER", place=label == "LOC",
                              linked=bool(adjacent), solo=not adjacent,
                              same=label in (left, right), linked_or_place=bool(adjacent) or label == "LOC")
            else:
                if label or not adjacent:
                    continue
                groups = dict(any=True, person=person, place="LOC" in (left, right),
                              after=bool(left), before=bool(right), both=bool(left and right),
                              after_person=left == "PER", before_person=right == "PER")
            for key, eligible in groups.items():
                if eligible:
                    yield tag, key, (t["start"], t["end"])
                    if bare:
                        yield tag, key+"_bare", (t["start"], t["end"])


def measure(rows, kind):
    counts = defaultdict(Counter)
    for start in range(0, len(rows), 128):
        batch = rows[start:start+128]
        texts = [" ".join(r.forms) for r in batch]
        for row, text, doc in zip(batch, texts, run(texts, "native"), strict=True):
            labels = dict(zip(ud.align(text, row.forms), row.tags, strict=True))
            for tag, key, span in proposals(doc):
                if tag == kind:
                    value = labels.get(span)
                    counts[key]["masked" if value is None else "inside" if value else "outside"] += 1
    return counts


def select(counts):
    eligible = []
    for key, c in counts.items():
        total = c["inside"] + c["outside"]
        if total >= 20 and 100*c["inside"] >= 85*total:
            eligible.append((c["inside"], -c["outside"], key))
    return max(eligible)[-1] if eligible else None


def main(output):
    prior = read(Path("validation/name-pair/pair.json"))
    check(digest(MODEL) == prior["gguf"], "wrong Arabic Q8")
    reserve = [r for k in ("iahlt", "ar_pud", "padt") for r in references(k)[0]]
    work = Path("out/name-links")
    work.mkdir(parents=True, exist_ok=True)
    report = dict(gguf=prior["gguf"], calibration=digest(Path(__file__)))
    for kind in ("NOUN", "X"):
        if kind == "X":
            names.NAME_TYPES.update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
        expected = prior["broader"] if kind == "X" else read(Path("validation/name-net/names.json"))["fit"]
        train, _, training = source("train", reserve, set(), 80000, work)
        val, rows, validation = source("val", reserve+train, {r.work for r in train}, 32000, work)
        check(training == expected["train"] and validation == expected["val"], "training or validation changed")
        counts = measure(rows, kind)
        report[kind] = dict(validation=validation, counts=counts, selected=select(counts))
        print(kind, report[kind]["selected"], flush=True)
    output.write_text(json.dumps(report, indent=2)+"\n")
    report["seal"] = digest(output)
    for kind in ("X", "NOUN"):
        if kind == "NOUN":
            names.NAME_TYPES.difference_update(names.TARGETS.index(k) for k in ("ORG", "FAC"))
        _, test, stats = source("test", reserve+train+val, {r.work for r in train+val}, 20000, work)
        selected = report[kind]["selected"]
        report[kind]["test"] = dict(source=stats, counts=measure(test, kind)[selected] if selected else {})
    output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
