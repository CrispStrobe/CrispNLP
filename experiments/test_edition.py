"""Fit edition profiles on the initial panel and run native inference on disjoint reports."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import unicodedata

import numpy as np

from paired_arabic import panel
from standalone import inputs
from test_vowel_spelling import rules

LETTER = {c: i for i, c in enumerate("ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة", 2)}
MARKS = ("", "َ", "ُ", "ِ", "ْ", "ً", "ٌ", "ٍ", "ّ", "َّ", "ُّ", "ِّ", "ًّ", "ٌّ", "ٍّ")
DIGITS = "0123456789abcde"


def pointed(rows):
    def render(word, labels):
        if min(labels) < 0:
            return word
        return "".join(c+MARKS[tag] for c, tag in zip(word, labels, strict=True))
    return "".join(" ".join(render(w, d) for w, d in row)+"\n" for _, row in rows)


def replay(rows, cache, name, tree):
    if hashlib.sha256(inputs(rows).encode()).hexdigest() != cache[name]:
        raise ValueError("input panel changed")
    a, b = cache[name+"_a"], cache[name+"_b"]
    first, second = a.argmax(1), b.argmax(1)
    compact = np.where((first > 0) & (second > 0), second, first)
    data = bytearray()
    pos = 0
    for _, row in rows:
        for word, _ in row:
            end = pos+len(word)
            data.extend(struct.pack("<I"+"i"*len(word), len(word), *(LETTER[c] for c in word)))
            data.extend(a[pos:end].tobytes())
            data.extend(b[pos:end].tobytes())
            pos = end
    native = subprocess.check_output(["./test-placement", tree], input=data)
    placed = np.frombuffer(native, dtype=[("tag", "u1"), ("score", "<f8")])["tag"]
    if pos != len(placed) or pos != len(compact):
        raise ValueError("score alignment")
    pos = 0
    result = []
    for _, row in rows:
        variants = []
        for word, _ in row:
            s = slice(pos, pos+len(word))
            variants.append(tuple(rules(word, choice[s], second[s]) for choice in (compact, placed)))
            pos += len(word)
        result.append(variants)
    return result


def digits(tags):
    return "".join(DIGITS[t] for t in tags)


def apply(word, labels, edits):
    src = digits(labels)
    if "W"+word+":"+src in edits:
        return edits["W"+word+":"+src]
    stem = edits.get("I"+word+":"+src[:-1])
    output = list(stem+src[-1] if stem else src)
    padded = "^"+word+"$"
    for j in range(len(src)-1 if stem else 0, len(src)):
        key = "L"+padded[j:j+3]+":"+src[j]
        output[j] = edits.get(key, src[j])
    return "".join(output)


def main():
    from cache_placement import fingerprints
    runtime, directory, scores, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import keys, words
    root = Path(directory)
    cache = np.load(scores, allow_pickle=False)
    if any(cache[k] != v for k, v in fingerprints(root).items()):
        raise ValueError("wrong compact pair")
    meta = json.loads((root/"placement.json").read_text())
    tree = root/"placement.txt"
    if hashlib.sha256(tree.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("wrong placement model")
    work = Path("arabic-cache")
    work.mkdir(exist_ok=True)
    initial, reserve = [[(book, row) for book, _, _, row in panel(work, flag)] for flag in (False, True)]
    protected = set().union(*(keys(row) for _, row in reserve))
    before = replay(initial, cache, "initial", tree)
    after = replay(reserve, cache, "reserve", tree)
    report = {"placement": meta["sha256"], "editions": {}, "works": {}}
    for author in sorted({book.split("/")[0] for book, _ in initial}):
        prefix = author+"/"
        indices = [i for i, (book, _) in enumerate(initial) if book.startswith(prefix)]
        selected = [i for i in indices if not keys(initial[i][1]) & protected]
        fit = [initial[i] for i in selected]
        held = [i for i, (book, _) in enumerate(reserve) if book.startswith(prefix)]
        test = [reserve[i] for i in held]
        if not fit or not test:
            raise ValueError("empty edition split")
        counts = Counter(reports=len(fit), excluded=len(indices)-len(fit))
        for i in selected:
            for (_, gold), (c, p) in zip(initial[i][1], before[i], strict=True):
                if min(gold) >= 0 and max(gold):
                    counts.update(words=1, compact=int(gold == c), placement=int(gold == p))
        wrapper = ["bash", "restore_arabic.sh"]
        profile = Path(author+".profile")
        sample = unicodedata.normalize("NFC", pointed(fit))
        raw = subprocess.check_output(wrapper+["fit-edition", root], input=sample, text=True)
        profile.write_text(raw)
        header, *body = raw.splitlines()
        version, mode, size = header.split()
        edits = dict(line.split() for line in body)
        if (version != "crisp-edition-1" or int(size) != len(edits) or
                int(mode) != int(counts["placement"] > counts["compact"])):
            raise ValueError("wrong decoder selection or profile")
        report["editions"][author] = dict(fit=counts, placed=bool(int(mode)),
                                          edits=Counter(k[0] for k in edits), bytes=len(raw.encode()),
                                          sha256=hashlib.sha256(raw.encode()).hexdigest())
        decoded = subprocess.check_output(wrapper+["--edition", profile, root], input=inputs(test), text=True)
        seen = {word for _, row in fit for word, _ in row}
        for i, line in zip(held, decoded.splitlines(), strict=True):
            book, row = reserve[i]
            totals = report["works"].setdefault(book, Counter())
            totals["reports"] += 1
            for (w, ref), pair, (actual, labels) in zip(row, after[i], words(line), strict=True):
                selected_labels = pair[int(mode)]
                if actual != w or digits(labels) != apply(w, selected_labels, edits):
                    raise ValueError("profile replay differs from native output")
                if min(ref) < 0 or not max(ref):
                    continue
                totals.update(words=1, compact=int(ref == pair[0]), placement=int(ref == pair[1]),
                              routed=int(ref == selected_labels), adapted=int(ref == labels),
                              fixed=int(pair[0] != ref == labels), lost=int(pair[0] == ref != labels),
                              changed=int(pair[0] != labels), unseen=int(w not in seen),
                              unseen_before=int(w not in seen and ref == selected_labels),
                              unseen_after=int(w not in seen and ref == labels))
        for book, _ in test:
            reference = meta["panels"]["reserve"][book]["counts"]
            observed = report["works"][book]
            if (reference["spelling"] != observed["compact"] or
                    any(reference[k] != observed[k] for k in ("words", "placement", "reports"))):
                raise ValueError("baseline changed")
        print(author, report["editions"][author], flush=True)
    Path(target).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
