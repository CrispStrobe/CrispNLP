"""Measure the existing C++ vowel spelling option on both single-file models."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate_recurrent import PANELS, paired
from standalone import inputs, records
from test_vowel_spelling import rules


def main():
    runtime, directory, source, candidates, binary, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import words
    data, root = Path(directory), Path(candidates)
    meta = json.loads((root/"placement.json").read_text())
    models = [(Path(source), meta["source"]), (root/"placement-q8_0.gguf", meta["q8_0"]["sha256"])]
    for path, digest in models:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected GGUF")
    results = {}
    for panel in ("dev", *PANELS):
        rows = list(records(data/(panel+".txt")))
        bare = inputs(rows)

        def run(*args):
            return subprocess.check_output([binary, *args], input=bare, text=True).splitlines()

        styled = []
        checks = {}
        for name, (path, _) in zip(("original", "placement"), models, strict=True):
            raw = run("--base", path)
            spelled = run("--vowel-spelling", "--base", path)
            for a, b in zip(raw, spelled, strict=True):
                for (u, orig), (v, new) in zip(words(a), words(b), strict=True):
                    if u != v or rules(u, orig, orig) != new:
                        raise ValueError("unexpected single-model spelling")
            checks[name] = paired(rows, raw, spelled)
            styled.append(spelled)
        checks["comparison"] = paired(rows, *styled)
        results[panel] = checks
    Path(target).write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
