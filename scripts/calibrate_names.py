"""Fit an Arabic component name selector using IAHLT validation only, then check separate data."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

import arabic_name_candidates as names
from check_names import MODEL, check, digest, read, run, ud

# Training counts each spelling at most once per document and polarity.
def spelling(token):
    if token["pos"] not in ("NOUN", "ADJ") or len(token.get("segments", [])) > 1:
        return None
    bare = "".join(c for c in token["text"] if c != "ـ" and not unicodedata.category(c).startswith("M"))
    bare = bare.replace("ٱ", "ا")
    if len(bare) < 3 or not all("ء" <= c <= "غ" or "ف" <= c <= "ي" for c in bare):
        return None
    return bare


def lexicon(rows):
    counts = Counter()
    seen = set()
    for row in rows:
        for form, label in zip(row.forms, row.tags, strict=True):
            if label is not None:
                key = spelling(dict(pos="NOUN", text=form))
                if key:
                    seen.add((row.work, key, label))
    counts.update((key, label) for _, key, label in seen)
    return sorted(key for (key, positive), n in counts.items() if positive and n >= 3 and n >= 19*counts[key, False])


def cell(doc, i, entities, bare):
    tag = doc["tokens"][i]["pos"]
    entity = entities[i]
    left, right = next((a, b) for a, b in doc["sentences"] if a <= i < b)
    neighbor = (i > left and entities[i-1] == entity) or (i+1 < right and entities[i+1] == entity)
    return 8 * (tag == "ADJ") + 4 * (entity == "LOC") + 2 * bare.startswith("ال") + int(neighbor)


def proposals(doc, vocabulary):
    labels = {(e["start"], e["end"]): e["label"] for e in doc["entities"]}
    entities = [labels.get((t["start"], t["end"])) for t in doc["tokens"]]
    for i, token in enumerate(doc["tokens"]):
        bare = spelling(token)
        if not bare or entities[i] == "ORG":
            continue
        named = entities[i] in ("PER", "LOC")
        span = token["start"], token["end"]
        if named:
            yield span, cell(doc, i, entities, bare)
        if bare in vocabulary:
            yield span, 16
            if named:
                yield span, 17


def partition(split, earlier, vocabulary):
    docs = {row.work for row in earlier}
    source, reserved = names.source(split)
    rows = list(names.word_rows(source, docs))
    excluded, overlap = names.screened(rows, earlier)
    retained = [row for i, row in enumerate(rows) if i not in excluded]
    counts = [Counter() for _ in range(18)]
    for start in range(0, len(retained), 256):
        batch = retained[start:start+256]
        texts = [" ".join(row.forms) for row in batch]
        for row, text, doc in zip(batch, texts, run(texts, "native"), strict=True):
            labels = dict(zip(ud.align(text, row.forms), row.tags, strict=True))
            for span, key in proposals(doc, vocabulary):
                value = labels.get(span)
                counts[key]["masked" if value is None else "inside" if value else "outside"] += 1
    return rows, dict(reserved=reserved, overlap=overlap, documents=len({r.work for r in retained}),
                      sentences=len(retained), words=sum(len(r.forms) for r in retained), cells=counts)


def choose(counts):
    # At least 30 labelled proposals and 90% mention membership, with a
    # 95% Wilson lower bound of at least 80% to reject sparse cells.
    x = counts["inside"]
    n = x + counts["outside"]
    if n < 30 or 10*x < 9*n:
        return False
    z = 1.96
    lower = (x + z*z/2 - z * (x*(1-x/n) + z*z/4)**0.5) / (n+z*z)
    return lower >= .80


def summarize(panel, active):
    panel["eligible_context"] = sum(panel["cells"][:16], Counter())
    panel["selected"] = sum((panel["cells"][i] for i in active), Counter())


def main():
    report = read(Path("validation/names/names.json"))
    check(digest(MODEL) == report["model"], "wrong published general model")
    train, reserved = names.source("train")
    rows = list(names.word_rows(train))
    del train
    vocabulary = lexicon(rows)
    payload = ("\n".join(vocabulary)+"\n").encode()
    validation, val = partition("val", rows, set(vocabulary))
    # Context cells partition the native entity proposals. The two lexical
    # arms overlap, so compare them as separate policies and never add them.
    context = [i for i, counts in enumerate(val["cells"][:16]) if choose(counts)]
    policies = [context] + [[i] for i in (16, 17) if choose(val["cells"][i])]
    active = max(policies, key=lambda group: sum(val["cells"][i]["inside"] for i in group))
    summarize(val, active)
    result = dict(model=digest(MODEL), calibration=digest(Path(__file__)), inputs=names.NER_PINS,
                  training_reserved=reserved, spellings=len(vocabulary), lexicon=hashlib.sha256(payload).hexdigest(),
                  validation=val, active=active)
    out = Path(sys.argv[1])
    out.write_text(json.dumps(result, indent=2)+"\n")
    print("validation", active, val["selected"], flush=True)
    # No held-out rows enter selection. Save the validation-only digest.
    result["validation_seal"] = digest(out)
    if active and active[0] >= 16:
        out.with_suffix(".txt").write_bytes(payload)
    _, test = partition("test", rows + validation, set(vocabulary))
    summarize(test, active)
    result["test"] = test
    out.write_text(json.dumps(result, indent=2)+"\n")
    print("test", test["selected"], flush=True)


if __name__ == "__main__":
    main()
