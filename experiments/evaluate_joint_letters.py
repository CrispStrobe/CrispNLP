"""Select separate bare and nonempty score strengths by exact native development words."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from standalone import inputs, records
from pack_joint import packed
from test_joint_letters import compare
from test_mixed import compare_reports, verify
from train_joint_letters import Joint, digest

GRID = (0., .0625, .125, .25, .5, 1.)


def combine(base, joint, placement, choice):
    result = base.copy()
    aux = joint[:, 1:].max(1)
    if placement:
        result[:, 0] += placement*(joint[:, 0]-aux)
    if choice:
        original = base[:, 1:].max(1)
        marks = result[:, 1:]
        marks += choice*(joint[:, 1:]-aux[:, None])
        marks[:] = original[:, None]+(marks-marks.max(1)[:, None])
    if not placement and np.any((result.argmax(1) == 0) != (base.argmax(1) == 0)):
        raise ValueError("unexpected raw placement change")
    return result


def exact(rows, lines):
    from arabic import words
    count = 0
    for (_, row), line in zip(rows, lines, strict=True):
        for (a, gold), (b, predicted) in zip(row, words(line), strict=True):
            if a != b:
                raise ValueError("changed input")
            count += min(gold) >= 0 and max(gold) > 0 and gold == predicted
    return count


def changes(rows, before, after):
    from arabic import words
    added = removed = fixed = lost = switched = 0
    for (_, row), a, b in zip(rows, before, after, strict=True):
        for (_, gold), (_, prior), (_, trial) in zip(row, words(a), words(b), strict=True):
            if min(gold) < 0 or not max(gold):
                continue
            for g, u, v in zip(gold, prior, trial, strict=True):
                added += not u and bool(v)
                removed += bool(u) and not v
                switched += bool(u and v and u != v)
                fixed += bool(u) != bool(g) == bool(v)
                lost += bool(u) == bool(g) != bool(v)
    return dict(added=added, removed=removed, fixed=fixed, lost=lost, switched=switched)


def run(runtime, executable, data, split, full, trained, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True)
    prior = json.loads((full/"pattern-evaluation.json").read_text())
    meta = json.loads((trained/"joint-fit.json").read_text())
    model, ranker = full/"model.gguf", full/"ranker.bin"
    verify(model, prior["model"])
    verify(ranker, prior["sha256"])
    verify(data/"sources.json", meta["sources"])
    verify(split/"transfer-data.json", meta["split"])
    params = trained/"joint.bin"
    verify(params, meta["sha256"])
    net = Joint().load(params)
    probe = out/"probe.bin"
    probe.write_bytes(packed(params.read_bytes(), 0., 0.))
    report = dict(model=prior["model"], full=prior["sha256"], network=meta["sha256"], grid=GRID,
                  probe={}, selection={}, panels={})
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=3) as pool:
        for panel in ("dev", "reserve", "transfer", "initial", "fresh"):
            rows = list(records((split if panel == "transfer" else data)/(panel+".txt")))
            text = inputs(rows)

            def decode(*args):
                return subprocess.check_output([binary, *args], input=text, text=True).splitlines()

            raw = pool.submit(subprocess.check_output, [binary, "beam-scores", ranker, model], input=text.encode())
            aux, error = compare(binary, probe, net, text)
            base = np.frombuffer(raw.result(), "<f4").reshape(-1, 15)
            if aux.shape != base.shape:
                raise ValueError("mismatched letter alignment")
            report["probe"][panel] = dict(letters=len(base), max_error=error)
            report["panels"][panel] = {}
            jobs = []
            for name, args in (("plain", []), ("ranked", [ranker])):
                def replay(pair):
                    path = Path(tmp)/("-".join(map(str, pair))+".bin")
                    combine(base, aux, *pair).tofile(path)
                    return decode("beam-replay", *args, path)

                if panel == "dev":
                    pairs = [(p, c) for p in GRID for c in GRID]
                    values = list(pool.map(lambda pair: exact(rows, replay(pair)), pairs))
                    best = pairs[values.index(max(values))]
                    diagnostic = best if any(best) else (.125, .125)
                    target = out/(name+".bin")
                    target.write_bytes(packed(params.read_bytes(), *diagnostic))
                    report["selection"][name] = dict(exact=values, best=best, tested=diagnostic,
                                                      sha256=digest(target), bytes=target.stat().st_size)
                    print(name, best, values, flush=True)
                settings = report["selection"][name]["tested"]
                expected = replay(settings)
                before = replay((0., 0.))
                job = pool.submit(decode, "--joint-letters", out/(name+".bin"), *args, model)
                jobs.append((name, job, expected, before))
            for name, job, expected, before in jobs:
                after = job.result()
                if after != expected:
                    raise ValueError(f"{panel} {name} fused replay mismatch")
                result = compare_reports(rows, before, after)
                result["edits"] = changes(rows, before, after)
                report["panels"][panel][name] = result
                print(panel, name, result["edits"], flush=True)
    probe.unlink()
    (out/"joint-eval.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
