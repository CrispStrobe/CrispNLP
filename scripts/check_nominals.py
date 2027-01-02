"""Audit optional Arabic nominal readings against fixed clitic and UD references."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unicodedata

from check_names import MODEL, check, digest, noor, read, run, ud, wiki
from check_articles import audit


def trace(parts, text):
    grouped = defaultdict(list)
    source = text.encode()
    for part in parts:
        a, b = part["start_byte"], part["end_byte"]
        check(0 <= a < b <= len(source) and source[a:b].decode() == part["text"], "invalid byte span")
        grouped[part["token"]].append(part)
    result = {}
    for i, (token, pieces) in enumerate(grouped.items()):
        span = pieces[0]["start_byte"], pieces[-1]["end_byte"]
        items = [(part["text"], part["upos"]) for part in pieces]
        check(token == i and "".join(x for x, _ in items).encode() == source[slice(*span)], "invalid parent")
        result[span] = SimpleNamespace(components=items, literal=len(items) > 1, tag=items[0][1])
    return result


def compare(texts, references, flags, panel):
    baseline, projected = [], []
    labels, spellings = Counter(), defaultdict(Counter)
    before = run(texts, "components", *flags)
    after = run(texts, "components", *flags, "--nominal-adverbs")
    for text, old, new, reference in zip(texts, before, after, references, strict=True):
        baseline.append(trace(old, text))
        projected.append(trace(new, text))
        gold = {}
        for span, items in reference:
            if items and (panel != "noorghateh" or span in baseline[-1]):
                gold.update(wiki.component_offsets(span[0], items))
        for a, b in zip(old, new, strict=True):
            if a == b:
                continue
            check(a["upos"] == "ADP" and dict(a, upos="NOUN") == b, "unexpected component change")
            label = gold.get((a["start_byte"], a["end_byte"]), "unaligned_or_masked")
            labels[label] += 1
            bare = "".join(c for c in a["text"] if c != "ـ" and not unicodedata.category(c).startswith("M"))
            spellings[bare.replace("ٱ", "ا")][label] += 1
    return baseline, projected, labels, dict(sorted(spellings.items()))


def evaluate(panel, prior):
    articles = panel in ("wikinews", "noorghateh")
    if articles:
        if panel == "wikinews":
            windows, _ = wiki.load(Path("WikiNews.pos.ref"))
            correct, before_label, after_label = "tag_hits", "PREP", "NOUN"
        else:
            words, _ = noor.load(Path("noor.xml"))
            windows = [words[i:i+noor.CHUNK] for i in range(0, len(words), noor.CHUNK)]
            correct, before_label, after_label = "component_coarse_correct", "particle", "nominal"
        forms = [[form for form, _ in window] for window in windows]
        texts = [" ".join(row) for row in forms]
        references = [list(zip(wiki.align(text, row), (parts for _, parts in window), strict=True))
                      for text, row, window in zip(texts, forms, windows, strict=True)]
        flags = ["--split-articles", "--resolve-names"]

        def score(traces):
            if panel == "wikinews":
                return wiki.evaluate(windows, texts, traces, set())
            return noor.score(windows, traces)
    else:
        source = read(ud.MANIFEST if panel == "padt" else ud.SOURCES)[panel]
        check(source["splits"]["test"] == prior["reference"], "changed UD source")
        data = ud.read_pinned(Path("data"), prior["reference"])[".conllu"]
        rows, _ = ud.dataset(data)
        groups = ud.ud_groups(data, rows)
        rows, groups = zip(*[(row, group) for row, group in zip(rows, groups, strict=True) if row.spans is not None])
        texts = [row.text for row in rows]
        references = [list(zip(r.spans, g, strict=True)) for r, g in zip(rows, groups, strict=True)]
        flags = []
        correct, before_label, after_label = "correct", "ADP", "NOUN"

        def score(traces):
            return ud.raw_ud(rows, groups, traces)["piece"]

    before, after, labels, spellings = compare(texts, references, flags, panel)
    old, new = score(before), score(after)
    check(old == prior["resolved" if articles else "baseline"], f"{panel} baseline mismatch")
    check(new[correct] - old[correct] == labels[after_label] - labels[before_label], "wrong paired delta")
    report = dict(reference=prior["reference"], flags=flags, baseline=old, nominal=new,
                  changed=sum(labels.values()), fixed=labels[after_label], lost=labels[before_label],
                  reference_labels=labels, by_form=spellings)
    if articles:
        counts = audit(windows, texts, before, after, panel, dict(native=old, articles=new))
        report["whole_words"] = counts["tagged"]
    return report


if __name__ == "__main__":
    prior = read(Path("validation/names/names.json"))
    check(digest(MODEL) == prior["model"], "wrong Arabic Q8")
    report = dict(model=prior["model"], scorer=digest(Path(__file__)), projection=digest(Path("src/document.cpp")))
    for name in ("wikinews", "noorghateh", "ar_pud", "padt"):
        result = report[name] = evaluate(name, prior[name])
        print(name, result["reference_labels"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
