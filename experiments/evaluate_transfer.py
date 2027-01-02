"""Measure compact transfer, replay controls and frozen readers in native C++."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_patterns import digest


def run(runtime, binary, data, split, previous, reader, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(binary.resolve())
    fit = json.loads((out/"transfer-fit.json").read_text())
    reference = json.loads((reader/"pattern-evaluation.json").read_text())
    model = previous/"model.gguf"
    verify(split/"transfer-data.json", fit["split"])
    verify(model, fit["model"])
    verify(previous/"compact.bin", fit["parent"])
    verify(reader/"model.gguf", reference["model"])
    verify(reader/"ranker.bin", reference["sha256"])
    commands = {"parent": ["--word-beam", previous/"compact.bin", model]}
    for name, meta in fit["arms"].items():
        path = out/(name+".bin")
        verify(path, meta["sha256"])
        commands[name] = ["--word-beam", path, model]
    study = dict(fit=digest(out/"transfer-fit.json"), reader=reference["model"],
                 ranked=reference["sha256"], ichkil=DIGESTS["q8_0"], panels={})
    with ThreadPoolExecutor(max_workers=3) as pool:
        for panel in ("dev", "reserve", "transfer"):
            pairs = [("parent", "replay"), ("parent", "mixed"), ("replay", "mixed")]
            if panel == "transfer":
                commands.update(base=["--vowel-spelling", "--final-tanwin", "--base", model],
                                ichkil=["--reader-spelling", original(Path("."), "q8_0")],
                                adapted=["--reader-spelling", reader/"model.gguf"],
                                ranked=["--word-beam", reader/"ranker.bin", reader/"model.gguf"])
                pairs.extend([("base", "parent"), ("ichkil", "adapted"), ("adapted", "ranked"),
                              ("ichkil", "ranked"), ("ichkil", "parent"), ("ichkil", "mixed")])
            rows = list(records((split if panel == "transfer" else data)/(panel+".txt")))
            text = inputs(rows)
            jobs = {k: pool.submit(subprocess.check_output, [binary, *args], input=text, text=True)
                    for k, args in commands.items()}
            decoded = {k: job.result().splitlines() for k, job in jobs.items()}
            study["panels"][panel] = {a+"_to_"+b: compare_reports(rows, decoded[a], decoded[b])
                                      for a, b in pairs}
    (out/"transfer-eval.json").write_text(json.dumps(study, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
