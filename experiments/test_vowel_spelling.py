"""Measure compact mark spelling, separate each rule and check the C++ output."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from evaluate_recurrent import paired, PANELS
from standalone import inputs, records


def rules(word, original, vote, long=True, tanwin=True):
    marks = list(original)
    if long:
        for i in range(1, len(word)):
            if marks[i] == 4 and (word[i], marks[i-1]) in {("ي", 3), ("ي", 11), ("و", 2), ("و", 10)}:
                marks[i] = 0
    if (tanwin and len(word) > 1 and word.endswith("ا") and marks[-2] in (0, 8)
            and not marks[-1] and vote[-1] == 5):
        marks[-1] = 5
    return marks


def main():
    runtime, data, root, binary = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import words
    root, data = Path(root), Path(data)
    old = json.loads((root/"compact-check.json").read_text())
    pilot, reviser = root/"pilot.gguf", root/"reviser.gguf"
    report = {}
    for panel in PANELS:
        rows = list(records(data/(panel+".txt")))
        text = inputs(rows)

        def run(*params):
            return subprocess.check_output([binary, *params], input=text, text=True).splitlines()

        before = run("--compact", pilot, reviser)
        vote = run("--base", reviser)
        after = run("--vowel-spelling", "--compact", pilot, reviser)
        result = paired(rows, before, after)
        for book, work in result["works"].items():
            if work["previous"] != old["compact"][panel]["works"][book]["standalone"]:
                raise ValueError(f"{book} baseline changed")
            work["ablation"] = Counter()
        for (book, row), a, b, c in zip(rows, before, vote, after, strict=True):
            for (w, ref), (u, orig), (v, second), (s, new) in zip(row, words(a), words(b), words(c), strict=True):
                if not w == u == v == s or rules(w, orig, second) != new:
                    raise ValueError("unexpected label change")
                if min(ref) < 0 or not max(ref):
                    continue
                totals = result["works"][book]["ablation"]
                totals["long_only"] += rules(w, orig, second, tanwin=False) == ref
                totals["tanwin_only"] += rules(w, orig, second, long=False) == ref
        report[panel] = result
    (data/"vowel-spelling.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
