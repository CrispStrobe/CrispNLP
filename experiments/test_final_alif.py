"""Audit whether the next most likely label on bare final alif can recover fatḥatan."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from evaluate_recurrent import PANELS
from standalone import inputs, records
from test_vowel_spelling import rules


def main():
    runtime, directory, source, metadata, binary, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import LABELS
    digest = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    if digest != json.loads(Path(metadata).read_text())["q8_0"]["sha256"]:
        raise ValueError("unexpected network")
    for args in (["--final-tanwin", "--base", source],
                 ["--vowel-spelling", "--final-tanwin", "--revise", source],
                 ["--vowel-spelling", "--final-tanwin", "--compact", source, source]):
        result = subprocess.run([binary, *args], input=b"", capture_output=True)
        if not result.returncode or b"--final-tanwin" not in result.stderr:
            raise ValueError("invalid single-file options accepted")
    results = dict(sha256=digest, panels={})
    for panel in ("dev", *PANELS):
        rows = list(records(Path(directory)/(panel+".txt")))
        raw = subprocess.check_output([binary, "probe-marks", source], input=inputs(rows).encode())
        scores = np.frombuffer(raw, dtype=np.float32).reshape(-1, len(LABELS))
        offset = 0
        books = {}
        actual = subprocess.check_output(
            [binary, "--vowel-spelling", "--final-tanwin", "--base", source], input=inputs(rows), text=True)
        for (book, row), line in zip(rows, actual.splitlines(), strict=True):
            expected = []
            counts = books.setdefault(book, Counter())
            for word, ref in row:
                logits = scores[offset:offset+len(word)]
                offset += len(word)
                votes = logits.argmax(1).tolist()
                marks = rules(word, votes, votes)
                eligible = len(word) >= 2 and word.endswith("ا") and not marks[-1] and marks[-2] in (0, 8)
                change = eligible and 1+logits[-1, 1:].argmax() == 5
                guarded = change and word[-2] != "و"
                rendered = marks[:-1]+[5] if guarded else marks
                expected.append("".join(c+LABELS[m] for c, m in zip(word, rendered, strict=True)))
                if min(ref) < 0 or not max(ref):
                    continue
                counts["words"] += 1
                counts["exact"] += marks == ref
                if not eligible:
                    continue
                counts["eligible"] += 1
                counts["missing"] += ref[-1] == 5
                if not change:
                    continue
                # Alif following plural waw can be silent. Check this guard separately.
                for prefix in ("", "guarded_"):
                    if prefix and word[-2] == "و":
                        continue
                    counts[prefix+"changed"] += 1
                    counts[prefix+"corrected"] += marks[:-1]+[5] == ref
                    counts[prefix+"lost"] += marks == ref
            if " ".join(expected) != line:
                raise ValueError("native final alif output changed")
        if offset != len(scores):
            raise ValueError("misaligned score stream")
        results["panels"][panel] = books
        print(panel, sum(books.values(), Counter()), flush=True)
    Path(target).write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
