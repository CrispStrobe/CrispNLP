"""Frozen Arabic readers on the two screened Tashkeela works, including raw spelling."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_patterns import digest


def run(runtime, binary, split, independent, adapted, target):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(binary.resolve())
    meta = json.loads((independent/"pattern-evaluation.json").read_text())
    prior = json.loads((adapted/"penalties.json").read_text())
    full = prior["variants"]["full"]["sha256"]
    verify(independent/"model.gguf", meta["model"])
    verify(independent/"ranker.bin", meta["sha256"])
    verify(adapted/"model.gguf", prior["model"])
    verify(adapted/"full.bin", full)
    rows = list(records(split/"transfer.txt"))
    text = inputs(rows)
    commands = {"ichkil": ["compare-spelling", original(Path("."), "q8_0")],
                "adapted": ["compare-spelling", adapted/"model.gguf"],
                "full": ["--word-beam", adapted/"full.bin", adapted/"model.gguf"],
                "independent": ["--word-beam", independent/"ranker.bin", independent/"model.gguf"]}
    outputs = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {k: pool.submit(subprocess.check_output, [binary, *args], input=text, text=True)
                for k, args in commands.items()}
        for name, job in jobs.items():
            lines = job.result().splitlines()
            if name in ("ichkil", "adapted"):
                raw, lines = zip(*(line.split("\t") for line in lines), strict=True)
                outputs[name+"_raw"] = raw
            outputs[name] = lines
    stats = dict(split=digest(split/"transfer-data.json"), model=meta["model"], independent=meta["sha256"],
                 reader=prior["model"], full=full, ichkil=DIGESTS["q8_0"], comparisons={})
    for a, b in (("ichkil_raw", "adapted_raw"), ("ichkil_raw", "ichkil"),
                 ("adapted_raw", "adapted"), ("ichkil", "adapted"), ("adapted", "full"),
                 ("ichkil", "full"), ("ichkil", "independent")):
        stats["comparisons"][a+"_to_"+b] = compare_reports(rows, outputs[a], outputs[b])
    target.write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
