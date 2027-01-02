"""Measure word-sequence scoring against the frozen two-network average."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_expanded import evaluate_candidates
from evaluate_joint_profiles import GRID, read_panel
from pack_joint import package
from standalone import inputs
from test_joint_letters import compare
from test_mixed import verify
from test_sequence import load, probe, reference
from train_joint_letters import Joint, digest


def evaluate(runtime, executable, cache, independent, adapted, partitions, earlier, mixed, special, trained, balanced, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    meta = json.loads((cache/"joint-cache.json").read_text())
    old = json.loads(partitions.read_text())
    previous = json.loads(earlier.read_text())
    verify(cache/"joint-cache.json", old["cache"])
    verify(partitions, previous["prior"])
    for name, result in previous["models"].items():
        if result["selected"] != "average" or result["tested"] != "average":
            raise ValueError("the frozen comparison requires the selected two-network average")
        old["models"][name]["fixed"] = result["profiles"]["average"]
    out.mkdir(exist_ok=True)
    first, second = mixed/"joint.bin", special/"special.bin"
    checkpoints = {"full": trained/"sequence.bin", "balanced": balanced/"balanced.bin"}
    fits, votes = {}, {}
    for key, path in checkpoints.items():
        fit = path.with_name(path.stem+"-fit.json")
        manifest = json.loads(fit.read_text())
        verify(path, manifest["sha256"])
        fits[key] = digest(fit)
        votes[key] = manifest["history"][manifest["epoch"]-1]["exact"]
    chosen = max(votes, key=votes.get)
    print("sequence calibration", votes, chosen, flush=True)
    seq = checkpoints[chosen]
    paths = dict(network=out/"average.bin", sequence=seq, combined=out/"combined.bin")
    paths["network"].write_bytes(package(first, second))
    verify(paths["network"], previous["networks"]["average"]["sha256"])
    paths["combined"].write_bytes(package(first, second, sequence=seq))
    info = dict(prior=digest(earlier), grid=GRID, fits=fits, votes=votes, chosen=chosen,
                networks={}, models={})
    for key in ("sequence", "combined"):
        path = paths[key]
        info["networks"][key] = dict(sha256=digest(path), bytes=path.stat().st_size, probe={})
    sequence = load(seq)
    left, right = Joint().load(first), Joint().load(second)

    def average(x):
        return (left(x)+right(x))/2

    data = {}
    for panel in PANELS:
        data[panel] = read_panel(cache, meta["panels"][panel], panel)
        rows, _, _, arrays = data[panel]
        text = inputs(rows)
        arrays["network"], _ = compare(binary, paths["network"], average, text, "t")
        expected = reference(sequence, text)
        for key in ("sequence", "combined"):
            scores = expected if key == "sequence" else (expected+arrays["network"])/2
            arrays[key], checks = probe(binary, paths[key], text, scores)
            info["networks"][key]["probe"][panel] = checks
        np.testing.assert_array_equal(arrays["combined"], (arrays["sequence"]+arrays["network"])/2)
        print(panel, info["networks"]["sequence"]["probe"][panel], flush=True)

    evaluate_candidates(binary, independent, adapted, meta, old, paths, info, data, out)
    (out/"sequence-eval.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
