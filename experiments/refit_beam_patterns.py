"""Fit the relative evidence for every competing reading in the full pattern ranker."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

from evaluate_beam_context import support
from evaluate_edit_gate import parent_weights
from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_context import digest
from train_word_beam import DIM, fit, pick, prepare, render
from tune_word_beam import penalize

GRID = (0., .25, .5, .75, 1.)


def joint(x, valid, y, keep):
    fitted = fit(x, valid, y, keep)
    # All three optional neural terms have nonnegative strengths in the file format.
    fitted[DIM:] = fitted[DIM:].clip(0, 4)
    if not np.all(np.isfinite(fitted)) or np.abs(fitted).max() > 100:
        raise ValueError("invalid joint coefficients")
    return fitted


def measure(x, valid, y, weights):
    scores = np.where(valid, x @ weights, -np.inf)
    keep = (y >= 0) & valid[:, 1]
    normalizer = np.logaddexp.reduce(scores[keep], axis=1)
    return dict(words=int(keep.sum()), exact=int((scores.argmax(1) == y).sum()),
                log_loss=float((normalizer-scores[keep, y[keep]]).mean()))


def select(x, valid, y, folds, costs, previous):
    votes = []
    for k in range(5):
        val = folds == k
        w = fit(x[:, :, :DIM], valid, y, ~val)
        old = np.append(penalize(w, costs["internal"], costs["ending"]), previous[DIM:])
        new = joint(x, valid, y, ~val)
        votes.append([measure(x[val], valid[val], y[val], (1-t)*old+t*new) for t in GRID])
    totals = [sum(row["exact"] for row in fold) for fold in zip(*votes)]
    chosen = GRID[np.argmax(totals)]
    # Retain the joint fit as a diagnostic even when all interpolation is rejected.
    tested = chosen or 1.
    final = joint(x, valid, y, folds >= 0)
    weights = (1-tested)*previous+tested*final
    return dict(grid=GRID, folds=votes, selected=chosen, tested=tested,
                prior=previous.tolist(), joint=final.tolist(), exported=weights.tolist())


def export(raw, root, weights):
    marks = json.loads((root/"patterns.json").read_text())
    context = json.loads((root/"context.json").read_text())
    offset = 20+marks["bytes"]
    end = len(raw)-context["bytes"]
    if raw[:4] != b"CWP1" or raw[offset:offset+4] != b"CWB2" or raw[end:end+4] != b"BCX1":
        raise ValueError("unexpected full ranker")
    result = bytearray(raw)
    struct.pack_into("<2d", result, 4, *weights[-2:])
    struct.pack_into("<49d", result, offset+8, *weights[:DIM])
    struct.pack_into("<d", result, end-8, weights[DIM])
    return bytes(result)


def main():
    runtime, data, binary, root, target, *other = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(binary.resolve())
    cache = other[0] if other else None
    target.mkdir()
    info = json.loads((root/"pattern-evaluation.json").read_text())
    model, table = root/"model.gguf", root/"ranker.bin"
    verify(model, info["model"])
    verify(table, info["sha256"])
    verify(data/"sources.json", json.loads((root/"patterns.json").read_text())["sources"])
    raw = table.read_bytes()
    prior, costs = parent_weights(root, raw, False)
    previous = np.append(prior, info["tested_strengths"])
    if export(raw, root, previous) != raw:
        raise ValueError("parent coefficients changed")
    result = dict(model=info["model"], previous=info["sha256"], ichkil=DIGESTS["q8_0"],
                  panels={}, reference={}, likelihood={}, groups={})
    known = support(data/"fit.txt")
    baseline = original(Path("."), "q8_0")
    output = target/"ranker.bin"
    jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            reports = list(records(data/(panel+".txt")))
            text = inputs(reports)
            ref = pool.submit(subprocess.check_output, [binary, "--reader-spelling", baseline],
                              input=text, text=True)
            x, valid, y, folds, readings, _ = prepare(binary, model, panel, reports, table, cache,
                                                      False, dimensions=DIM+3)
            if panel == "dev":
                sel = select(x, valid, y, folds, costs, previous)
                result["selection"] = sel
                weights = np.array(sel["exported"])
                output.write_bytes(export(raw, root, weights))
                print("selected", sel["selected"], "tested", sel["tested"], flush=True)
            words = (word for _, row in reports for word, _ in row)
            supported = np.array([(word, "".join(format(t, "x") for t in beam[0])) in known
                                  for word, beam in zip(words, readings, strict=True)])
            before, after = (pick(x, valid, w) for w in (previous, weights))
            groups = {}
            for flag, name in enumerate(("unsupported", "supported")):
                mask = supported == flag
                groups[name] = dict(corrected=int((mask & (before != y) & (after == y)).sum()),
                                    lost=int((mask & (before == y) & (after != y)).sum()))
            result["groups"][panel] = groups
            result["likelihood"][panel] = [measure(x, valid, y, w) for w in (previous, weights)]
            first, final = (render(reports, readings, pred) for pred in (before, after))
            cmd = [binary, "--word-beam", output, model]
            native = pool.submit(subprocess.check_output, cmd, input=text, text=True)
            jobs.append((panel, native, ref, reports, final))
            result["panels"][panel] = compare_reports(reports, first, final)
            for book, record in result["panels"][panel]["works"].items():
                if record["previous"] != info["panels"][panel]["works"][book]["standalone"]:
                    raise ValueError("previous ranker changed")
            print(panel, result["likelihood"][panel], groups, flush=True)
            del x
        for panel, native, ref, reports, final in jobs:
            lines = native.result().splitlines()
            if lines != final:
                raise ValueError("native output mismatch on "+panel)
            result["reference"][panel] = compare_reports(reports, ref.result().splitlines(), lines)
    result.update(bytes=output.stat().st_size, sha256=digest(output))
    (target/"refit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
