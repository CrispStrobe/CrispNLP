"""Measure standalone Q8 predictions and isolate changes in mark placement."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from standalone import inputs, records
from test_conditional import check_positions, fixed_positions, rank_coverage
from test_mixed import check_statistics, compare_reports, verify


def main():
    runtime, data, binary, previous, target, *folders = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import LABELS
    check_positions()
    check_statistics()
    models = {"original": Path(previous)}
    runs = {}
    for folder in map(Path, folders):
        name = folder.name
        if name in models:
            raise ValueError("duplicate model")
        train = json.loads((folder/"student.json").read_text())
        verify(Path(data)/"sources.json", train["sources"])
        verify(models["original"], train["source"])
        models[name] = folder/"attention-q8_0.gguf"
        verify(models[name], train["q8_0"]["sha256"])
        runs[name] = dict(baseline=train["source"], candidate=train["q8_0"]["sha256"],
                          panels={}, fixed={}, ranks={})
    if not runs:
        raise ValueError("no comparisons")
    for panel in ("dev", "initial", "reserve", "fresh"):
        rows = list(records(Path(data)/(panel+".txt")))
        bare = inputs(rows)

        def run(name):
            cmd = [binary, "--vowel-spelling", "--final-tanwin", "--base", models[name]]
            return subprocess.check_output(cmd, input=bare, text=True).splitlines()

        def probe(name):
            cmd = [binary, "probe-marks", models[name]]
            raw = subprocess.check_output(cmd, input=bare.encode())
            return np.frombuffer(raw, dtype=np.float32).reshape(-1, len(LABELS))

        with ThreadPoolExecutor(max_workers=3) as pool:
            decoded = {k: pool.submit(run, k) for k in models}
            scores = {k: pool.submit(probe, k) for k in runs}
            before = decoded["original"].result()
            for name, result in runs.items():
                direct = decoded[name].result()
                matrix = scores[name].result()
                fixed = fixed_positions(before, matrix)
                ranks = rank_coverage(rows, before, matrix)
                result["ranks"][panel] = ranks
                for field, lines in (("panels", direct), ("fixed", fixed)):
                    comparison = compare_reports(rows, before, lines)
                    result[field][panel] = comparison
                    exact = comparison["total"]["standalone"]["exact"]
                    if field == "fixed" and exact != ranks["top1"]:
                        raise ValueError("inconsistent fixed-position predictions")
                    print(panel, name, field, exact, comparison["reports"], flush=True)
    Path(target).write_text(json.dumps(runs, indent=2)+"\n")


if __name__ == "__main__":
    main()
