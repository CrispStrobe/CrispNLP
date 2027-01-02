"""Measure distillation with the original 15-label decoder on both sides."""
import json
from pathlib import Path
import subprocess
import sys

from standalone import inputs, records
from test_mixed import compare_reports, verify


def main():
    runtime, data, binary, previous, folder, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    train = json.loads((Path(folder)/"student.json").read_text())
    model = Path(folder)/"attention-q8_0.gguf"
    verify(Path(data)/"sources.json", train["sources"])
    verify(Path(previous), train["source"])
    verify(model, train["q8_0"]["sha256"])
    result = dict(baseline=train["source"], candidate=train["q8_0"]["sha256"], panels={})
    for panel in ("initial", "reserve", "dev", "fresh"):
        rows = list(records(Path(data)/(panel+".txt")))
        bare = inputs(rows)

        def run(path):
            args = [binary, "--vowel-spelling", "--final-tanwin", "--base", path]
            return subprocess.check_output(args, input=bare, text=True).splitlines()

        report = compare_reports(rows, run(previous), run(model))
        result["panels"][panel] = report
        print(panel, report["total"], flush=True)
    Path(target).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
