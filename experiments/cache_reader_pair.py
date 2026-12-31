"""Cache raw GRU and context logits for the independent reader comparison."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from cache_joint_panels import PANELS
from evaluate_joint_profiles import read_panel
from standalone import inputs
from test_mixed import verify
from train_beam_context import digest


def cache(binary, source, sequence, gru, folder):
    binary = str(binary.resolve())
    meta = json.loads((source/"joint-cache.json").read_text())
    model, joint = gru/"gru-q8_0.gguf", sequence/"combined.bin"
    verify(model, json.loads((gru/"gru-fit.json").read_text())["q8_0"]["sha256"])
    verify(joint, json.loads((sequence/"sequence-eval.json").read_text())["networks"]["combined"]["sha256"])
    folder.mkdir(exist_ok=True, parents=True)
    report = dict(cache=digest(source/"joint-cache.json"), model=digest(model), context=digest(joint), panels={})

    def run(name):
        rows, _, offsets, _ = read_panel(source, meta["panels"][name], name)
        text = inputs(rows).encode()
        record = {}
        for tag, command, path in (("gru", "probe-marks", model), ("context", "joint-scores", joint)):
            target = folder/(name+"-"+tag)
            data = subprocess.check_output([binary, command, path], input=text)
            scores = np.frombuffer(data, "<f4").reshape(-1, 15)
            if len(scores) != offsets[-1] or not np.isfinite(scores).all():
                raise ValueError("invalid score matrix")
            target.write_bytes(data)
            record[tag] = digest(target)
        print(name, flush=True)
        return record

    with ThreadPoolExecutor(max_workers=3) as pool:
        report["panels"] = dict(zip(PANELS, pool.map(run, PANELS), strict=True))
    (folder/"pair-cache.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
