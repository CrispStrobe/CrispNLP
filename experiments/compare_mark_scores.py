"""Check whether weighted scores improve the two-pass model on normalized inputs."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from standalone import inputs, records


def logits(binary, model, text):
    raw = subprocess.check_output([binary, "probe-marks", model], input=text)
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 15)


def candidates(a, b):
    x, y = a.argmax(-1), b.argmax(-1)
    shared = (x > 0) & (y > 0)
    yield "pilot", x
    yield "fresh", y
    yield "compact", np.where(shared, y, x)
    yield "nonzero", np.where(x > 0, b[:, 1:].argmax(-1)+1, 0)
    for weight in (.25, .5, 1., 2.):
        vote = (a*weight+b)[:, 1:].argmax(-1)+1
        yield str(weight), np.where(x > 0, vote, 0)
        yield "shared"+str(weight), np.where(shared, vote, x)


def main():
    directory, root, binary = sys.argv[1:]
    model, data = Path(root), Path(directory)
    results = {}
    for panel in ("dev", "initial", "fresh", "reserve"):
        rows = list(records(data/(panel+".txt")))
        text = inputs(rows).encode()
        first = logits(binary, model/"pilot.gguf", text)
        second = logits(binary, model/"reviser.gguf", text)
        variants = dict(candidates(first, second))
        counts = {}
        pos = 0
        for book, row in rows:
            c = counts.setdefault(book, Counter())
            for word, ref in row:
                span = slice(pos, pos+len(word))
                pos += len(word)
                if min(ref) < 0 or not max(ref):
                    continue
                c["words"] += 1
                for name, pred in variants.items():
                    c[name] += pred[span].tolist() == ref
        if pos != len(first) or first.shape != second.shape:
            raise ValueError("score alignment")
        results[panel] = counts
    (data/"choices.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
