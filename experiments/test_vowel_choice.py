"""Pair native decoded words after training the reviser with a weighted vowel loss."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate_recurrent import paired, PANELS
from standalone import inputs, records


def main():
    runtime, directory, source, binary = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from devotional import EXPECTED
    data = Path(directory)
    meta = json.loads((data/"choice.json").read_text())
    pilot, old, new = data/"pilot.gguf", Path(source), data/"choice.gguf"
    for path, digest in ((pilot, EXPECTED["pilot"]), (old, meta["source"]), (new, meta["sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("unexpected network")
    results = {}
    for panel in ("dev", *PANELS):
        rows = list(records(data/(panel+".txt")))
        bare = inputs(rows)
        first = subprocess.check_output([binary, "--base", pilot], input=bare, text=True)

        def restore(path):
            return subprocess.check_output([binary, "--vowel-spelling", "--revise", path], input=first, text=True)

        before, after = restore(old), restore(new)
        if panel == "fresh":
            full = [binary, "--vowel-spelling", "--compact", pilot, new]
            if after != subprocess.check_output(full, input=bare, text=True):
                raise ValueError("inconsistent compact revision")
        results[panel] = paired(rows, before.splitlines(), after.splitlines())
        print(panel, results[panel]["total"], flush=True)
    (data/"choice-native.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
