"""Combine the frozen reading model with the native Arabic word ranker."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_context import Context, context, digest, reading, rows
from train_word_beam import DIM, fit, pick, prepare, reader_header, render
from tune_word_beam import penalize

GRID = (0., .125, .25, .5, .75, 1., 1.5, 2.)


def support(fit_file):
    counts = Counter((w, t) for _, row in rows(fit_file) for w, t in row if "f" not in t and t.strip("0"))
    return {pair for pair, n in counts.items() if n >= 3}


@torch.no_grad()
def replay(net, known, reports, readings, native):
    # Rebuild the support gate from strings, independently of native fingerprints.
    loc, words, choices = [], [], []
    covered = 0
    pos = 0
    for _, row in reports:
        padded = ["^", "^"]+[word for word, _ in row]+["$", "$"]
        for i, (word, _) in enumerate(row):
            tags = ["".join(format(t, "x") for t in seq) for seq in readings[pos]]
            if (word, tags[0]) in known:
                alternatives = [(j, tag) for j, tag in enumerate(tags) if (word, tag) in known]
                if len(alternatives) >= 2:
                    covered += 1
                    keys = sum((context(padded[i+d]) for d in (0, 1, 3, 4)), [])
                    for j, tag in alternatives:
                        loc.append((pos, j))
                        words.append(keys)
                        choices.append(reading(word, tag))
            pos += 1
    expected = np.zeros_like(native)
    if loc:
        values = net(torch.tensor(words), torch.tensor(choices)).numpy().ravel()
        expected[tuple(zip(*loc))] = values
        # The zero cells are deliberately left untouched for unsupported proposals.
        indices = tuple(zip(*loc))
        expected[indices] -= expected[indices[0], 0]
    error = float(np.abs(native-expected).max())
    if not error < 1e-4:
        raise ValueError(f"context score mismatch {error}")
    return dict(words=covered, alternatives=len(loc)-covered, max_error=error)


def calibrate(x, valid, y, folds, costs):
    votes = []
    for fold in range(5):
        val = folds == fold
        w = fit(x[:, :, :DIM], valid, y, ~val)
        w = penalize(w, costs["internal"], costs["ending"])
        held = x[val]
        votes.append([int((pick(held, valid[val], np.append(w, t)) == y[val]).sum()) for t in GRID])
    if sum(f[0] for f in votes) != costs["exact"]:
        raise ValueError("development baseline mismatch")
    best = GRID[np.sum(votes, axis=0).argmax()]
    return dict(grid=GRID, folds=votes, strength=best)


def combine(raw, header, strength, net):
    if not raw.startswith(header+b"CWB1"):
        raise ValueError("expected a full version 1 table")
    return header+b"CWB2"+raw[len(header)+4:]+struct.pack("<d", strength)+net


def main():
    runtime, data, binary, previous, context_dir, target, *other = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(binary.resolve())
    cache = other[0] if other else None
    target.mkdir()
    prior = json.loads((previous/"penalties.json").read_text())
    full = prior["variants"]["full"]
    model, table = previous/"model.gguf", previous/"full.bin"
    verify(model, prior["model"])
    verify(table, full["sha256"])
    verify(data/"sources.json", prior["sources"])
    meta = json.loads((context_dir/"context.json").read_text())
    verify(data/"sources.json", meta["sources"])
    params = context_dir/"context.bin"
    verify(params, meta["sha256"])
    net = Context().load(params)
    raw = table.read_bytes()
    reader = raw.startswith(b"CWR1")
    header = reader_header(model) if reader else b""
    ranker = target/"ranker.bin"
    ranker.write_bytes(combine(raw, header, 0., params.read_bytes()))
    weights = np.frombuffer(raw, "<f8", offset=len(header)+8, count=DIM)
    result = dict(model=prior["model"], previous=full["sha256"], context=meta["sha256"],
                  ichkil=DIGESTS["q8_0"], panels={}, reference={}, probe={})
    baseline = original(Path("."), "q8_0")
    known = support(data/"fit.txt")
    jobs = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            reports = list(records(data/(panel+".txt")))
            text = inputs(reports)
            ref = pool.submit(subprocess.check_output, [binary, "--reader-spelling", baseline],
                              input=text, text=True)
            x, valid, y, folds, readings, _ = prepare(binary, model, panel, reports, ranker, cache,
                                                      reader, dimensions=DIM+1)
            result["probe"][panel] = replay(net, known, reports, readings, x[:, :, -1])
            if panel == "dev":
                selection = calibrate(x, valid, y, folds, full["selection"])
                result["selection"] = selection
                print(selection, flush=True)
                # If dev rejects the network, still test one prespecified diagnostic weight.
                strength = selection["strength"] or .5
                result["tested_strength"] = strength
                ranker.write_bytes(combine(raw, header, strength, params.read_bytes()))
            before = render(reports, readings, pick(x[:, :, :DIM], valid, weights))
            after = render(reports, readings, pick(x, valid, np.append(weights, strength)))
            cmd = [binary, "--word-beam", ranker, model]
            native = pool.submit(subprocess.check_output, cmd, input=text, text=True)
            jobs.append((panel, native, ref, reports, after))
            result["panels"][panel] = compare_reports(reports, before, after)
            for book, record in result["panels"][panel]["works"].items():
                if record["previous"] != full["panels"][panel]["works"][book]["standalone"]:
                    raise ValueError("original ranker changed")
            print(panel, result["panels"][panel]["total"], result["probe"][panel], flush=True)
            del x
        for panel, native, ref, reports, after in jobs:
            lines = native.result().splitlines()
            if lines != after:
                raise ValueError("native output mismatch on "+panel)
            result["reference"][panel] = compare_reports(reports, ref.result().splitlines(), lines)
    result.update(bytes=ranker.stat().st_size, sha256=digest(ranker))
    (target/"evaluation.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
