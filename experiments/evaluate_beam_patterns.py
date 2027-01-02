"""Calibrate shared mark scores separately for supported and unsupported Q8 readings."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

from evaluate_beam_context import support
from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_context import digest
from train_beam_patterns import Patterns, centers, neighbor
from train_word_beam import DIM, fit, prepare, reader_header, render
from tune_word_beam import penalize

GRID = (0., .0625, .125, .25, .5, .75, 1., 1.5)
GROUPS = ("unsupported", "supported")


def combine(raw, header, strengths, params):
    if not raw.startswith(header) or raw[len(header):len(header)+4] not in (b"CWB1", b"CWB2"):
        raise ValueError("unexpected parent table")
    return header+struct.pack("<4sdd", b"CWP1", *strengths)+params+raw[len(header):]


@torch.no_grad()
def replay(net, reports, readings, known, native):
    # Rebuild the support decision from training strings, independently of native hashes.
    features, supported, active = [], [], []
    for _, row in reports:
        words = ["^"]+[word for word, _ in row]+["$"]
        for i, (word, _) in enumerate(row):
            base = readings[len(supported)][0]
            supported.append(known is not None and (word, "".join(format(t, "x") for t in base)) in known)
            mask = "".join("1" if t else "0" for t in base)
            sides = neighbor(words[i])+neighbor(words[i+2])
            features.extend(k+sides for k in centers(word, mask))
            active.append([j for j, t in enumerate(base) if t])
    values = torch.cat([net(batch) for batch in torch.tensor(features).split(8192)]).double().numpy()
    expected = np.zeros_like(native)
    offset = 0
    for i, beam in enumerate(readings):
        for j in active[i]:
            logits = values[offset]
            offset += 1
            base = logits[beam[0][j]-1]
            for k, tags in enumerate(beam):
                second = j+1 == len(tags) if known is None else supported[i]
                expected[i, k, int(second)] += logits[tags[j]-1]-base
    error = float(np.abs(expected-native).max())
    if not error < .0002 or offset != len(values):
        raise ValueError(f"pattern score difference {error}")
    return np.array(supported), dict(positions=len(values), max_error=error)


def calibrate(x, valid, y, folds, costs, extra, supported):
    # The two features are mutually exclusive. Maximizing each separately is
    # equivalent to searching their Cartesian product for total exact words.
    votes = {name: [] for name in GROUPS}
    for fold in range(5):
        val = folds == fold
        weights = fit(x[:, :, :DIM], valid, y, ~val)
        previous = np.append(penalize(weights, costs["internal"], costs["ending"]), extra)
        scores = np.where(valid[val], x[val, :, :-2] @ previous, -np.inf)
        for j, name in enumerate(GROUPS):
            group = supported[val] == j
            raw = scores[group]
            delta = x[val, :, -2+j][group]
            votes[name].append([int(((raw+t*delta).argmax(1) == y[val][group]).sum()) for t in GRID])
    best = [GRID[np.sum(votes[name], axis=0).argmax()] for name in GROUPS]
    return dict(grid=GRID, folds=votes, strengths=best)


def breakdown(reports, readings, known, supported, y, previous, trial, parent):
    groups = {name: Counter() for name in GROUPS}
    blocked = {name: Counter() for name in ("unknown_base", "fixed_rival")}
    i = -1
    for _, row in reports:
        for word, ref in row:
            i += 1
            if min(ref) < 0 or max(ref) == 0:
                continue
            counts = groups[GROUPS[int(supported[i])]]
            counts["words"] += 1
            counts["previous"] += int(previous[i] == y[i])
            counts["trial"] += int(trial[i] == y[i])
            counts["corrected"] += int(previous[i] != y[i] == trial[i])
            counts["lost"] += int(previous[i] == y[i] != trial[i])
            if y[i] < 0 or parent[i].argmax() == y[i]:
                continue
            if not supported[i]:
                reason = "unknown_base"
            else:
                fixed = [j for j, seq in enumerate(readings[i])
                         if not j or (word, "".join(format(t, "x") for t in seq)) not in known]
                if y[i] not in fixed or max(fixed, key=parent[i].__getitem__) == y[i]:
                    continue
                reason = "fixed_rival"
            if previous[i] == y[i]:
                raise ValueError("previous support bound violated")
            blocked[reason]["words"] += 1
            blocked[reason]["corrected"] += int(trial[i] == y[i])
    return dict(groups=groups, blocked=blocked)


def main():
    runtime, data, binary, previous, directory, target, *other = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(binary.resolve())
    cache = other[0] if other else None
    target.mkdir()
    prior = json.loads((previous/"penalties.json").read_text())
    full = prior["variants"]["full"]
    model = previous/"model.gguf"
    verify(model, prior["model"])
    verify(data/"sources.json", prior["sources"])
    contextual = (previous/"evaluation.json").exists()
    if contextual:
        old = json.loads((previous/"evaluation.json").read_text())
        if old["previous"] != full["sha256"] or not old["selection"]["strength"]:
            raise ValueError("expected selected context model")
        table = previous/"ranker.bin"
        extra = [old["selection"]["strength"]]
    else:
        old, table, extra = full, previous/"full.bin", []
    verify(table, old["sha256"])
    raw = table.read_bytes()
    header = reader_header(model) if raw.startswith(b"CWR1") else b""
    weights = np.frombuffer(raw, "<f8", offset=len(header)+8, count=DIM)
    prior_weights = np.append(weights, extra)
    meta = json.loads((directory/"patterns.json").read_text())
    verify(data/"sources.json", meta["sources"])
    params = directory/"patterns.bin"
    verify(params, meta["sha256"])
    net = Patterns().load(params)
    ranker = target/"ranker.bin"
    ranker.write_bytes(combine(raw, header, (0., 0.), params.read_bytes()))
    result = dict(model=prior["model"], previous=old["sha256"], patterns=meta["sha256"],
                  ichkil=DIGESTS["q8_0"], panels={}, reference={}, probe={}, breakdown={})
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
                                                      bool(header), dimensions=len(prior_weights)+2)
            supported, result["probe"][panel] = replay(net, reports, readings, known, x[:, :, -2:])
            if panel == "dev":
                selection = calibrate(x, valid, y, folds, full["selection"], extra, supported)
                result["selection"] = selection
                print(selection, flush=True)
                strengths = selection["strengths"] if any(selection["strengths"]) else [.125, .125]
                result["tested_strengths"] = strengths
                ranker.write_bytes(combine(raw, header, strengths, params.read_bytes()))
            parent = np.where(valid, x[:, :, :DIM] @ weights, -np.inf)
            old_scores = np.where(valid, x[:, :, :-2] @ prior_weights, -np.inf)
            before = old_scores.argmax(1)
            after = (old_scores+x[:, :, -2:] @ strengths).argmax(1)
            result["breakdown"][panel] = breakdown(reports, readings, known, supported, y, before, after, parent)
            first, final = (render(reports, readings, pred) for pred in (before, after))
            cmd = [binary, "--word-beam", ranker, model]
            native = pool.submit(subprocess.check_output, cmd, input=text, text=True)
            jobs.append((panel, native, ref, reports, final))
            result["panels"][panel] = compare_reports(reports, first, final)
            for book, record in result["panels"][panel]["works"].items():
                if record["previous"] != old["panels"][panel]["works"][book]["standalone"]:
                    raise ValueError("parent predictions changed")
            print(panel, result["panels"][panel]["total"], result["breakdown"][panel], flush=True)
            del x
        for panel, native, ref, reports, final in jobs:
            lines = native.result().splitlines()
            if lines != final:
                raise ValueError("native output mismatch on "+panel)
            result["reference"][panel] = compare_reports(reports, ref.result().splitlines(), lines)
    result.update(bytes=ranker.stat().st_size, sha256=digest(ranker))
    (target/"pattern-evaluation.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
