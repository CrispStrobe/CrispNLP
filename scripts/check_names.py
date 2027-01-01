"""Measure Arabic name resolution with fixed segmentation and unchanged published references."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import arabic_literal_selection as ud
import arabic_noorghateh_eval as noor
import arabic_wikinews_eval as wiki
from check_articles import audit
from hq_arabic import NER_PINS
from report_refinement import check, digest, read

BINARY = Path("build/crispnlp")
MODEL = Path("inputs/ar.gguf")
ARCHIVE = Path("evaluation/docs/validation/nlp/arabic-single-pass/scores.json")


def run(texts, fmt, *options):
    args = [BINARY, "analyze", "ar", "--model", MODEL, "--format", fmt, "--lines", *options]
    raw = subprocess.check_output(args, input=("\n".join(texts) + "\n").encode())
    lines = raw.splitlines()
    check(len(texts) == len(lines), "line count changed")
    return [json.loads(line) for line in lines]


def compare(texts, split=False):
    flags = ["--split-articles"] if split else []
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(run, texts, *args) for args in
                 (("components", *flags), ("components", *flags, "--resolve-names"), ("native",))]
        before, after, native = [task.result() for task in tasks]
    for text, doc, old, new in zip(texts, native, before, after, strict=True):
        check(doc["text"] == text, "native text changed")
        entities = {(e["start"], e["end"]): e["label"] for e in doc["entities"]}
        for part, result in zip(old, new, strict=True):
            token = doc["tokens"][part["token"]]
            parent = (token["start"], token["end"])
            if part == result:
                continue
            check(part["upos"] == token["pos"] == "X" and dict(part, upos="PROPN") == result
                  and entities.get(parent) in {"PER", "LOC"}, "unexpected component change")
        yield doc, entities, old, new


def iahlt(split):
    path = Path("iahlt_ner_" + split + ".jsonl")
    check(digest(path) == NER_PINS[split], "wrong IAHLT split")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    counts = Counter()
    windows = []
    for row in records:
        text = row["text"].replace("\n", " ").replace("\r", " ")
        offsets = [0]
        for char in text:
            offsets.append(offsets[-1] + len(char.encode()))
        gold = [(offsets[a], offsets[b]) for a, b, label in row["label"] if label in {"PER", "GPE", "LOC"}]
        # Tokenize without the model so that the same C++ sentence rules apply.
        # Shorter records cannot contain more than 512 tokens.
        cuts = [0]
        if len(text) > 512:
            cmd = [BINARY, "analyze", "ar", "--format", "native", "--lines"]
            doc = json.loads(subprocess.check_output(cmd, input=(text+"\n").encode()))
            for begin, end in doc["sentences"]:
                if end - begin <= 512:
                    continue
                for token in range(begin + 480, end, 480):
                    cuts.append(doc["tokens"][token]["start"])
        if len(cuts) > 1:
            counts["windowed_records"] += 1
        raw = text.encode()
        for start, end in zip(cuts, cuts[1:] + [len(raw)], strict=True):
            windows.append((raw[start:end].decode(), start, gold))
    counts["windows"] = len(windows)
    for start in range(0, len(windows), 256):
        batch = windows[start:start+256]
        texts = [text for text, _, _ in batch]
        for (_, base, gold), (doc, entities, old, new) in zip(batch, compare(texts), strict=True):
            for part, result in zip(old, new, strict=True):
                key = part["upos"]
                if key not in {"X", "ADP"}:
                    continue
                parent = doc["tokens"][part["token"]]
                named = entities.get((parent["start"], parent["end"])) in {"PER", "LOC"}
                inside = any(a <= base + part["start_byte"] and base + part["end_byte"] <= b for a, b in gold)
                counts[key] += 1
                counts[key + "_inside"] += inside
                counts[key + "_named"] += named
                counts[key + "_named_inside"] += named and inside
                if part != result:
                    counts["proposed"] += 1
                    counts["proposed_inside"] += inside
    return dict(records=len(records), sha256=NER_PINS[split], **counts)


def traces(texts, split=False, groups=None):
    before, after, changes = [], [], Counter()
    for i, (doc, entities, old, new) in enumerate(compare(texts, split)):
        for pieces, rows in [(old, before), (new, after)]:
            row = {}
            for part in pieces:
                token = doc["tokens"][part["token"]]
                parent = (token["start"], token["end"])
                item = row.setdefault(parent, SimpleNamespace(tag=part["upos"], components=[], literal=False))
                item.components.append((part["text"], part["upos"]))
                item.literal = len(item.components) > 1
            rows.append(row)
        if groups is not None:
            gold = {}
            spans = wiki.align(texts[i], [form for form, _ in groups[i]])
            for span, (_, labels) in zip(spans, groups[i], strict=True):
                if labels:
                    gold.update(wiki.component_offsets(span[0], labels))
        for part, result in zip(old, new, strict=True):
            changes["proposed"] += part != result
            if groups is None or part["upos"] not in {"X", "ADP"}:
                continue
            if gold.get((part["start_byte"], part["end_byte"])) == "NOUN":
                key = part["upos"]
                token = doc["tokens"][part["token"]]
                label = entities.get((token["start"], token["end"]))
                changes[key + "_on_noun"] += 1
                changes[key + "_on_noun_named"] += label in {"PER", "LOC"}
                changes[key + "_on_noun_changed"] += part != result
    return before, after, changes


def treebank(name):
    source = read(ud.MANIFEST if name == "padt" else ud.SOURCES)[name]
    pins = source["splits"]["test"]
    source_text = ud.read_pinned(Path("data"), pins)[".conllu"]
    rows, _ = ud.dataset(source_text)
    groups = ud.ud_groups(source_text, rows)
    rows, groups = zip(*[(r, g) for r, g in zip(rows, groups, strict=True) if r.spans is not None])
    before, after, changes = traces([r.text for r in rows])
    old = ud.raw_ud(rows, groups, before)["piece"]
    new = ud.raw_ud(rows, groups, after)["piece"]
    baseline = read(ARCHIVE)["treebanks"][name]["arms"]["released"]["raw"]["piece"]
    check(old == baseline, "UD baseline changed")
    return dict(reference=pins, baseline=old, resolved=new, changes=changes)


def articles(name):
    previous = read(Path("validation/articles")/(name+".json"))
    if name == "wikinews":
        groups, _ = wiki.load(Path("WikiNews.pos.ref"))
    else:
        words, _ = noor.load(Path("noor.xml"))
        groups = [words[i:i+noor.CHUNK] for i in range(0, len(words), noor.CHUNK)]
    texts = [" ".join(form for form, _ in window) for window in groups]
    before, after, changes = traces(texts, True, groups if name == "wikinews" else None)

    def score(rows):
        return wiki.evaluate(groups, texts, rows, set()) if name == "wikinews" else noor.score(groups, rows)

    old, new = score(before), score(after)
    check(old == previous["articles"], "article baseline changed")
    paired = audit(groups, texts, before, after, name, dict(native=old, articles=new))
    return dict(reference=previous["reference"], baseline=old, resolved=new, changes=changes, paired=paired)


if __name__ == "__main__":
    check(digest(MODEL) == read(Path("validation/articles/wikinews.json"))["model"], "wrong Arabic Q8")
    out = Path(sys.argv[1])
    report = dict(scorer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), model=digest(MODEL))
    for panel, function in (("wikinews", articles), ("noorghateh", articles),
                            ("ar_pud", treebank), ("padt", treebank), ("val", iahlt), ("test", iahlt)):
        report[panel] = function(panel)
        print(panel, report[panel].get("changes", report[panel]), flush=True)
        out.write_text(json.dumps(report, indent=2)+"\n")
