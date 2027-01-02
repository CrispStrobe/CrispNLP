"""Cache paired native classifier scores for offline Arabic placement experiments."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from compare_mark_scores import logits
from standalone import inputs, records


def panels(runtime, data):
    for name in ("dev", "initial", "fresh", "reserve"):
        yield name, list(records(data/(name + ".txt")))
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare
    groups, inventory = prepare(Path("arabic-cache"))
    original = runtime/"docs/validation/nlp/vowels/train.json"
    if inventory != json.loads(original.read_text())["counts"]:
        raise ValueError("pilot split changed")
    yield "uyun", [(book, row) for book, (role, rows) in groups.items()
                   if role == "test" for row in rows]


def fingerprints(root):
    files = json.loads((root/"compact-check.json").read_text())["files"]
    result = {}
    for filename, meta in files.items():
        digest = hashlib.sha256((root/filename).read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise ValueError("weights changed")
        result[filename] = digest
    return result


def main():
    runtime, data, root, binary, target = sys.argv[1:]
    root = Path(root)
    arrays = fingerprints(root)
    for name, rows in panels(Path(runtime), Path(data)):
        text = inputs(rows).encode()
        arrays[name] = hashlib.sha256(text).hexdigest()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lambda m: logits(binary, root/m, text), ("pilot.gguf", "reviser.gguf"))
        if a.shape != b.shape or len(a) != sum(len(w) for _, row in rows for w, _ in row):
            raise ValueError("score alignment")
        arrays[name+"_a"], arrays[name+"_b"] = a, b
        print(name, a.shape, flush=True)
    np.savez(target, **arrays)


if __name__ == "__main__":
    main()
