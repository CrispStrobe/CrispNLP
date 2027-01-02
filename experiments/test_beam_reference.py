"""Decode the same reports with each full table, its GGUF alone and original Ichkil."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify


def main():
    runtime, data, executable, independent, adapted, target = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    commands = {"ichkil": ["--reader-spelling", original(Path("."), "q8_0")]}
    result = dict(ichkil=DIGESTS["q8_0"], panels={}, models={})
    for name, root in (("independent", independent), ("adapted", adapted)):
        model = root/"model.gguf"
        table = root/"full.bin"
        prior = json.loads((root/"penalties.json").read_text())
        verify(data/"sources.json", prior["sources"])
        verify(model, prior["model"])
        verify(table, prior["variants"]["full"]["sha256"])
        result["models"][name] = dict(model=prior["model"], full=prior["variants"]["full"]["sha256"])
        mode = ["--reader-spelling"] if name == "adapted" else ["--vowel-spelling", "--final-tanwin", "--base"]
        commands[name] = ["--word-beam", table, model]
        commands[name+"_base"] = [*mode, model]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for panel in ("reserve", "initial", "dev", "fresh"):
            rows = list(records(data/(panel+".txt")))
            text = inputs(rows)
            jobs = {k: pool.submit(subprocess.check_output, [binary, *args], input=text, text=True)
                    for k, args in commands.items()}
            decoded = {k: job.result().splitlines() for k, job in jobs.items()}
            comparisons = {}
            for name in result["models"]:
                for ref in ("ichkil", name+"_base"):
                    report = compare_reports(rows, decoded[ref], decoded[name])
                    comparisons[name+"_vs_"+ref] = report
                    print(panel, name, ref, report["total"]["paired"], report["reports"], flush=True)
            result["panels"][panel] = comparisons
    target.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
