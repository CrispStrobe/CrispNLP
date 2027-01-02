"""Check the two-GGUF path, measure optional spelling and count mark placement errors."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate_recurrent import paired, PANELS
from standalone import inputs, records


def main():
    runtime, data, root, binary = sys.argv[1:]
    root, data = Path(root), Path(data)
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import words
    from devotional import EXPECTED
    pilot, reviser = root/"pilot.gguf", root/"reviser.gguf"
    metadata = json.loads((root/"neural.json").read_text())
    report = {"files": {}, "placement": {}, "style": {}, "compact": {}}
    for path, digest in ((pilot, EXPECTED["pilot"]), (reviser, metadata["sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path.name} digest mismatch")
        report["files"][path.name] = {"sha256": digest, "bytes": path.stat().st_size}
    for name in PANELS:
        rows = list(records(data/(name+".txt")))
        text = inputs(rows)

        def run(*params, source=text):
            return subprocess.check_output([binary, *params], input=source, text=True)

        first = run("--base", pilot)
        result = run("--compact", pilot, reviser)
        if result != run("--revise", reviser, source=first):
            raise ValueError("two-pass output mismatch")
        style = run("--explicit-la", "--compact", pilot, reviser)
        report["compact"][name] = paired(rows, first.splitlines(), result.splitlines())
        report["style"][name] = paired(rows, result.splitlines(), style.splitlines())
        counts = {}
        for (book, row), line in zip(rows, result.splitlines(), strict=True):
            c = counts.setdefault(book, Counter())
            for (w, ref), (v, pred) in zip(row, words(line), strict=True):
                if w != v:
                    raise ValueError("alignment")
                if min(ref) < 0 or max(ref) == 0:
                    continue
                c["words"] += 1
                placement = any(bool(a) != bool(b) for a, b in zip(ref, pred, strict=True))
                wrong = any(a and b and a != b for a, b in zip(ref, pred, strict=True))
                c["placement_only"] += placement and not wrong
                c["choice_only"] += wrong and not placement
                c["both"] += wrong and placement
                c["exact"] += ref == pred
        report["placement"][name] = counts
    (root/"compact-check.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
