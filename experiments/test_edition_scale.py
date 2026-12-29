"""Measure the cost of edition supervision and recover non-overlapping calibration passages."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unicodedata

import numpy as np

from paired_arabic import panel
from standalone import inputs
from standalone_data import novel_spans
from test_edition import apply, digits, pointed, replay


def score(wrapper, root, fit, test, predictions, path=None):
    raw = subprocess.check_output(wrapper+["fit-edition", root],
                                  input=unicodedata.normalize("NFC", pointed(fit)), text=True)
    header, *body = raw.splitlines()
    mode = int(header.split()[1])
    edits = dict(line.split() for line in body)
    live = None
    if path:
        from arabic import words
        path.write_text(raw)
        output = subprocess.check_output(wrapper+["--edition", path, root], input=inputs(test), text=True)
        live = [list(words(line)) for line in output.splitlines()]
        if len(live) != len(test):
            raise ValueError("wrong number of reports")
    counts = Counter()
    for i, ((_, row), variants) in enumerate(zip(test, predictions, strict=True)):
        if live is not None and len(live[i]) != len(row):
            raise ValueError("wrong word count")
        for j, ((w, gold), pair) in enumerate(zip(row, variants, strict=True)):
            actual = apply(w, pair[mode], edits)
            if live is not None and (live[i][j][0] != w or digits(live[i][j][1]) != actual):
                raise ValueError("native edition mismatch")
            if min(gold) < 0 or not max(gold):
                continue
            chosen = actual == digits(gold)
            counts.update(words=1, routed=int(pair[mode] == gold), adapted=int(chosen),
                          fixed=int(pair[0] != gold and chosen), lost=int(pair[0] == gold and not chosen))
    return dict(lines=len(fit), labels=sum(min(d) >= 0 and max(d) > 0 for _, row in fit for _, d in row),
                placed=bool(mode), edits=len(edits), bytes=len(raw.encode()),
                sha256=hashlib.sha256(raw.encode()).hexdigest(), **counts)


def main():
    runtime, directory, scores, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import keys
    root = Path(directory)
    cache = np.load(scores, allow_pickle=False)
    report = json.loads(Path(target).with_name("edition.json").read_text())
    work = Path("arabic-cache")
    initial, reserve = [[(b, r) for b, _, _, r in panel(work, flag)] for flag in (False, True)]
    protected = set().union(*(keys(row) for _, row in reserve))
    variants = replay(reserve, cache, "reserve", root/"placement.txt")
    output = {}
    for author, profile in report["editions"].items():
        prefix = author+"/"
        fit, recovered = [], []
        for book, row in initial:
            if book.startswith(prefix):
                if keys(row) & protected:
                    recovered.extend((book, piece) for piece in novel_spans(row, protected))
                else:
                    fit.append((book, row))
        if any(keys(row) & protected for _, row in recovered):
            raise ValueError("calibration overlap")
        chosen = [i for i, (book, _) in enumerate(reserve) if book.startswith(prefix)]
        test = [reserve[i] for i in chosen]
        predictions = [variants[i] for i in chosen]

        def run(rows, path=None):
            return score(["bash", "restore_arabic.sh"], root, rows, test, predictions, path)

        results = output[author] = {str(n): run(fit[:n]) for n in (1, 3, 5) if n < len(fit)}
        full = results["full"] = run(fit)
        if full["sha256"] != profile["sha256"]:
            raise ValueError("inconsistent profile")
        if recovered:
            results["spans"] = run(fit+recovered, Path(author+"-spans.profile"))
        print(author, results, flush=True)
    Path(target).write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
