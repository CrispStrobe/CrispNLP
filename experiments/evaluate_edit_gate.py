"""Fit, export and verify confidence thresholds on independent Arabic pattern rankers."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

from evaluate_beam_context import support
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_beam_context import digest
from train_edit_gate import FEATURES, apply, decisions, select
from train_word_beam import DIM, prepare, render


def parent_weights(root, raw, compact):
    if compact:
        if raw[:4] != b"CWM1":
            raise ValueError("expected compact scorer")
        return np.array([1., 1.]+[0.]*(DIM-2)), None
    meta = json.loads((root/"patterns.json").read_text())
    offset = 20+meta["bytes"]
    if raw[:4] != b"CWP1" or raw[offset:offset+4] != b"CWB2":
        raise ValueError("expected full contextual ranker")
    previous = json.loads((root/"evaluation.json").read_text())
    costs = json.loads((root/"penalties.json").read_text())["variants"]["full"]["selection"]
    weights = np.frombuffer(raw, "<f8", offset=offset+8, count=DIM)
    return np.append(weights, previous["selection"]["strength"]), costs


def trace(binary, ranker, model, text, cache, panel, decision, w):
    if cache:
        path = cache/(panel+".bin")  # already verified by prepare()
    else:
        path = None
    with tempfile.TemporaryDirectory() as work:
        if path is None:
            path = Path(work)/"scores.bin"
            path.write_bytes(subprocess.check_output([binary, "beam-scores", ranker, model], input=text.encode()))
        raw = subprocess.check_output([binary, "beam-decisions", ranker, path], input=text, text=True)
    actual = np.fromstring(raw, sep=" ").reshape(-1, 4+FEATURES)
    a, b, z = decision
    if not np.array_equal(actual[:, :3], np.column_stack((a, b, apply(decision, w)))):
        raise ValueError("confidence decisions changed")
    scores = float(np.abs(actual[:, 3]-z @ w).max())
    features = float(np.abs(actual[:, 4:]-z).max())
    if not max(scores, features) < 1e-8:
        raise ValueError(f"confidence mismatch {scores} {features}")
    return dict(words=len(a), edits=int((a != b).sum()), scores=scores, features=features)


def changes(rows, y, a, b, chosen, supported):
    groups = {name: Counter() for name in ("unsupported", "supported")}
    i = -1
    for _, row in rows:
        for _, ref in row:
            i += 1
            if min(ref) < 0 or max(ref) == 0:
                continue
            counts = groups["supported" if supported[i] else "unsupported"]
            counts["words"] += 1
            if a[i] == b[i]:
                continue
            counts["changes"] += 1
            counts["corrected"] += int(b[i] == y[i])
            counts["lost"] += int(a[i] == y[i])
            if chosen[i] != b[i]:
                counts["rejected"] += 1
                counts["protected"] += int(a[i] == y[i])
                counts["forgone"] += int(b[i] == y[i])
    return groups


def main():
    runtime, data, binary, root, target, *other = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(binary.resolve())
    cache = other[0] if other else None
    compact = (root/"compact-patterns.json").exists()
    info = json.loads((root/("compact-patterns.json" if compact else "pattern-evaluation.json")).read_text())
    model = root/"model.gguf"
    ranker = root/("compact.bin" if compact else "ranker.bin")
    verify(model, info["model"])
    verify(ranker, info["sha256"])
    verify(data/"sources.json", json.loads((root/"patterns.json").read_text())["sources"])
    raw = ranker.read_bytes()
    prior, costs = parent_weights(root, raw, compact)
    strengths = struct.unpack_from("<dd", raw, 4)
    known = support(data/"fit.txt")
    target.mkdir()
    gated = target/"gate.bin"
    result = dict(model=info["model"], previous=info["sha256"], compact=compact,
                  panels={}, probe={}, groups={}, parent={})
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            reports = list(records(data/(panel+".txt")))
            text = inputs(reports)
            prepared = prepare(binary, model, panel, reports, ranker, cache, False, dimensions=len(prior)+2)
            x, valid, y, _, readings, _ = prepared
            words = (word for _, row in reports for word, _ in row)
            supported = np.array([(word, "".join(format(t, "x") for t in beam[0])) in known
                                  for word, beam in zip(words, readings, strict=True)])
            # A table-free file cannot observe support at inference. Use it for reporting only.
            feature = np.zeros_like(supported) if compact else supported
            if panel == "dev":
                sel = select(prepared, prior, strengths, feature, costs)
                print(sel, flush=True)
                result["selection"] = sel
                w = np.array(sel["weights"])
                gated.write_bytes(struct.pack("<4s12d", b"CWG1", *w)+raw)
            decision = decisions(x, valid, readings, prior, strengths, feature)
            result["probe"][panel] = trace(binary, gated, model, text, cache, panel, decision, w)
            a, b, _ = decision
            chosen = apply(decision, w)
            result["groups"][panel] = changes(reports, y, a, b, chosen, supported)
            parent, before, final = (render(reports, readings, pred) for pred in (a, b, chosen))
            if compare_reports(reports, parent, before) != info["panels"][panel]:
                raise ValueError("published results changed on "+panel)
            jobs.append((panel, pool.submit(subprocess.check_output, [binary, "--word-beam", gated, model],
                                            input=text, text=True), final))
            result["panels"][panel] = compare_reports(reports, before, final)
            result["parent"][panel] = compare_reports(reports, parent, final)
            print(panel, result["groups"][panel], result["panels"][panel]["reports"], flush=True)
            del prepared, x
        for panel, job, expected in jobs:
            if job.result().splitlines() != expected:
                raise ValueError("native output mismatch on "+panel)
    result.update(bytes=gated.stat().st_size, sha256=digest(gated))
    (target/"gate.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
