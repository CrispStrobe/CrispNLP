"""Use the pinned pilot's two full held-out volumes with no calibration or selection."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from standalone import inputs
from test_vowel_spelling import rules


def main():
    runtime, model, binary, output = sys.argv[1:]
    runtime, model = Path(runtime), Path(model)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare
    from eval_arabic import compare
    validation = runtime/"docs/validation/nlp/vowels"
    groups, inventory = prepare(Path("arabic-cache"))
    if inventory != json.loads((validation/"train.json").read_text())["counts"]:
        raise ValueError("pilot split changed")
    baseline = json.loads((validation/"native.json").read_text())["q8_0"]
    pair = json.loads((model/"compact-check.json").read_text())["files"]
    for filename, meta in pair.items():
        if hashlib.sha256((model/filename).read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError("weight mismatch")
    if baseline["sha256"] != pair["pilot.gguf"]["sha256"]:
        raise ValueError("pilot changed")
    report = {}
    for book, (role, rows) in groups.items():
        if role != "test":
            continue
        text = inputs((book, row) for row in rows).encode()

        def run(name):
            raw = subprocess.check_output([binary, "probe-marks", model/name], input=text)
            return np.frombuffer(raw, dtype="<f4").reshape(-1, 15).argmax(-1)

        with ThreadPoolExecutor(max_workers=2) as pool:
            pilot, fresh = pool.map(run, ("pilot.gguf", "reviser.gguf"))
        compact = np.where((pilot > 0) & (fresh > 0), fresh, pilot)
        result = dict(reports=len(rows), pilot=Counter(), fresh=Counter(), compact=Counter(),
                      spelling=Counter(), paired=Counter(), errors=Counter())
        position = 0
        for row in rows:
            predicted = {name: [] for name in ("pilot", "fresh", "compact", "spelling")}
            for w, ref in row:
                s = slice(position, position+len(w))
                position += len(w)
                a, b, c = pilot[s].tolist(), fresh[s].tolist(), compact[s].tolist()
                for name, labels in zip(predicted, (a, b, c, rules(w, c, b)), strict=True):
                    predicted[name].append((w, labels))
                if min(ref) < 0 or not max(ref):
                    continue
                result["paired"]["corrected"] += a != ref == c
                result["paired"]["lost"] += a == ref != c
                result["paired"]["changed"] += a != c
                wrong = any(x and y and x != y for x, y in zip(c, ref, strict=True))
                placement = any(bool(x) != bool(y) for x, y in zip(c, ref, strict=True))
                result["errors"]["choice_only"] += wrong and not placement
                result["errors"]["placement_only"] += placement and not wrong
                result["errors"]["both"] += wrong and placement
            for name in predicted:
                compare(row, predicted[name], result[name])
        if position != len(pilot) or result["pilot"] != baseline["works"][book]:
            raise ValueError(f"{book} does not reproduce the original pilot")
        report[book] = result
        print(book, result, flush=True)
    if report.keys() != baseline["works"].keys():
        raise ValueError("incomplete test panel")
    Path(output).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
