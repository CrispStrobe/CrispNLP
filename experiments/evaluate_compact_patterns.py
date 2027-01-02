"""Measure the shared mark network with just the independent Q8 scores."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

from evaluate_beam_patterns import GRID, replay
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_patterns import Patterns, digest
from train_word_beam import DIM, prepare, render


def pick(x, valid, internal, ending):
    raw = x[:, :, 0]+x[:, :, 1]+(internal*x[:, :, -2]+ending*x[:, :, -1])
    return np.where(valid, raw, -np.inf).argmax(1)


def main():
    runtime, data, binary, full, directory, target, *other = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(binary.resolve())
    cache = other[0] if other else None
    target.mkdir()
    prior = json.loads((full/"pattern-evaluation.json").read_text())
    model, ranker = full/"model.gguf", full/"ranker.bin"
    verify(model, prior["model"])
    verify(ranker, prior["sha256"])
    meta = json.loads((directory/"patterns.json").read_text())
    verify(data/"sources.json", meta["sources"])
    params = directory/"patterns.bin"
    verify(params, prior["patterns"])
    net = Patterns().load(params)
    compact = target/"compact.bin"
    compact.write_bytes(struct.pack("<4sdd", b"CWM1", 0., 0.)+params.read_bytes())
    result = dict(model=prior["model"], full=prior["sha256"], patterns=prior["patterns"],
                  panels={}, comparison={}, ranked={}, probe={})
    jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            reports = list(records(data/(panel+".txt")))
            text = inputs(reports)
            original = pool.submit(subprocess.check_output, [binary, "--word-beam", ranker, model],
                                   input=text, text=True)
            x, valid, y, _, readings, base = prepare(binary, model, panel, reports, compact, cache,
                                                    False, dimensions=DIM+2)
            _, result["probe"][panel] = replay(net, reports, readings, None, x[:, :, -2:])
            if panel == "dev":
                votes = [[int((pick(x, valid, a, b) == y).sum()) for b in GRID] for a in GRID]
                i, j = np.unravel_index(np.argmax(votes), (len(GRID), len(GRID)))
                if not np.all(pick(x, valid, 0., 0.) == 0):
                    raise ValueError("base reading changed")
                strengths = GRID[i], GRID[j]
                result["selection"] = dict(grid=GRID, votes=votes, strengths=strengths)
                print("selected", strengths, votes[i][j], flush=True)
                compact.write_bytes(struct.pack("<4sdd", b"CWM1", *strengths)+params.read_bytes())
            predicted = render(reports, readings, pick(x, valid, *strengths))
            cmd = [binary, "--word-beam", compact, model]
            native = pool.submit(subprocess.check_output, cmd, input=text, text=True)
            jobs.append((panel, native, original, reports, base, predicted))
            del x
        for panel, native, original, reports, base, predicted in jobs:
            lines = native.result().splitlines()
            if lines != predicted:
                raise ValueError("compact output mismatch on "+panel)
            ranked = original.result().splitlines()
            result["panels"][panel] = compare_reports(reports, base, lines)
            result["comparison"][panel] = compare_reports(reports, ranked, lines)
            result["ranked"][panel] = compare_reports(reports, base, ranked)
            for book, record in result["ranked"][panel]["works"].items():
                if record["standalone"] != prior["panels"][panel]["works"][book]["standalone"]:
                    raise ValueError("full ranker changed")
            print(panel, result["panels"][panel]["total"], flush=True)
    result.update(bytes=compact.stat().st_size, sha256=digest(compact))
    (target/"compact-patterns.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
