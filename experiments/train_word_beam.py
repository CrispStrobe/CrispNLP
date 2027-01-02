"""Fit complete Arabic readings from a single Q8 model and screened context counts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

from standalone import inputs, records
from test_mixed import compare_reports, verify
from test_vowel_spelling import rules

DIM, WIDTH = 49, 12
STRENGTH = (0., .25, .5, .75, 1.)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def reader_header(model):
    """Use the verified Ichkil mapping for normalized Arabic and non-overlapping windows."""
    import gguf
    from arabic import IDS, LABELS
    from ichkil_model import metadata
    reader = gguf.GGUFReader(str(model))
    window = metadata(reader, "window")
    labels = metadata(reader, "head.marks.labels")
    if metadata(reader, "overlap") or not 1 <= window <= 4096 or labels[:2] != ["", ""]:
        raise ValueError("unexpected reader configuration")
    ids = {chr(c): i for c, i in zip(metadata(reader, "char.codepoints"),
                                      metadata(reader, "char.ids"), strict=True)}
    mapping = [0]*(len(IDS)+1)
    for letter, idx in IDS.items():
        mapping[idx] = ids[letter]
    marks = [labels.index(mark) for mark in LABELS[1:]]
    if sorted(marks) != list(range(2, 16)):
        raise ValueError("unexpected reader labels")
    return struct.pack("<4sHB", b"CWR1", window, len(mapping))+bytes(mapping)+bytes(marks)


def proposals(word, scores, reader=False):
    """Independent beam replay, including the guarded final-alif vote."""
    raw = scores.argmax(1).tolist()
    votes = list(raw)
    if reader:
        if len(word) > 1 and word.endswith("ا") and votes[-2] in (5, 12) and not votes[-1]:
            votes[-2:] = [8 if votes[-2] == 12 else 0, 5]
    elif not raw[-1] and word.endswith("ا") and len(word) > 1 and word[-2] != "و":
        votes[-1] = int(1+scores[-1, 1:].argmax())
    base = rules(word, votes if reader else raw, votes)
    beam = [(0., ())]
    for j, mark in enumerate(base):
        if not mark or mark != raw[j]:
            beam = [(gap, seq+(mark,)) for gap, seq in beam]
            continue
        order = 1+np.argsort(-scores[j, 1:], kind="stable")[:3]
        options = [(int(k), float(scores[j, mark])-float(scores[j, k])) for k in order]
        beam = sorted(((gap+delta, seq+(k,)) for gap, seq in beam for k, delta in options),
                      key=lambda pair: pair[0])[:WIDTH]
    return beam


def prepare(binary, model, panel, rows, counts, cache, reader, dimensions=DIM):
    text = inputs(rows).encode()
    if cache:
        info = json.loads((cache/"beam-cache.json").read_text())
        verify(model, info["model"])
        item = info["panels"][panel]
        if digest(text) != item["input"]:
            raise ValueError("cached report order changed")
        raw = (cache/(panel+".bin")).read_bytes()
        if digest(raw) != item["scores"]:
            raise ValueError("unexpected cached scores")
        checksum = item["base"]
    else:
        mode = ["--reader-spelling"] if reader else ["--vowel-spelling", "--final-tanwin", "--base"]
        with ThreadPoolExecutor(max_workers=2) as pool:
            job = pool.submit(subprocess.check_output, [binary, "beam-scores", counts, model], input=text)
            checksum = digest(subprocess.check_output([binary, *mode, model], input=text))
            raw = job.result()
    scores = np.frombuffer(raw, dtype="<f4").reshape(-1, 15)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"scores.bin"
        path.write_bytes(raw)
        output = subprocess.check_output([binary, "beam-features", counts, path], input=text)
    groups = iter(output.rstrip().split(b"\n\n"))
    total = sum(len(row) for _, row in rows)
    x = np.zeros((total, WIDTH, dimensions))
    y = np.full(total, -1)
    folds = np.empty(total, dtype=np.int64)
    valid = np.zeros((total, WIDTH), dtype=bool)
    readings = []
    pos = n = 0
    for report, (_, row) in enumerate(rows):
        for word, ref in row:
            beam = proposals(word, scores[pos:pos+len(word)], reader)
            pos += len(word)
            group = next(groups).splitlines()
            for j, (line, (gap, seq)) in enumerate(zip(group, beam, strict=True)):
                fields = line.split()
                if len(fields) != dimensions+1 or tuple(int(chr(c), 16) for c in fields[0]) != seq:
                    raise ValueError("candidate mismatch")
                x[n, j] = list(map(float, fields[1:]))
                if abs(x[n, j, :2].sum()+gap) > 1e-8:
                    raise ValueError("neural gap mismatch")
                valid[n, j] = True
                if tuple(ref) == seq and min(ref) >= 0 and max(ref) > 0:
                    y[n] = j
            readings.append([seq for _, seq in beam])
            folds[n] = report % 5
            n += 1
    if next(groups, None) is not None or pos != len(scores) or not np.isfinite(x).all():
        raise ValueError("score alignment")
    if np.any(x[:, 0]):
        raise ValueError("first candidate must be the baseline")
    base = render(rows, readings, np.zeros(total, dtype=int))
    if digest(("".join(s+"\n" for s in base)).encode()) != checksum:
        raise ValueError("baseline spelling drift")
    return x, valid, y, folds, readings, base


def render(rows, readings, indices):
    from arabic import LABELS
    result = []
    pos = 0
    for _, row in rows:
        words = []
        for word, _ in row:
            tags = readings[pos][indices[pos]]
            words.append("".join(c+LABELS[m] for c, m in zip(word, tags, strict=True)))
            pos += 1
        result.append(" ".join(words))
    return result


def fit(x, valid, y, subset):
    keep = subset & (y >= 0) & valid[:, 1]
    features, mask, gold = (torch.from_numpy(a[keep]) for a in (x, valid, y))
    prior = torch.zeros(x.shape[-1], dtype=torch.double)
    prior[:2] = 1.
    params = prior.clone().requires_grad_()
    opt = torch.optim.LBFGS([params], max_iter=80, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad(set_to_none=True)
        scores = (features @ params).masked_fill(~mask, -torch.inf)
        loss = torch.nn.functional.cross_entropy(scores, gold, reduction="sum")
        loss = loss + 16*(params-prior).square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    return params.detach().numpy()


def select(dev):
    x, valid, y, folds = dev[:4]
    prior = np.zeros(DIM)
    prior[:2] = 1.
    votes = []
    for fold in range(5):
        val = folds == fold
        w = fit(x, valid, y, ~val)
        predictions = [pick(x[val], valid[val], prior+t*(w-prior)) for t in STRENGTH]
        votes.append([int((pred == y[val]).sum()) for pred in predictions])
    strength = STRENGTH[np.argmax(np.sum(votes, axis=0))]
    final = fit(x, valid, y, folds >= 0)
    return dict(strength=strength, grid=STRENGTH, folds=votes), prior+strength*(final-prior), final


def pick(x, valid, weights):
    return np.where(valid, x @ weights, -np.inf).argmax(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "model", "metadata", "binary", "target"):
        parser.add_argument(name, type=Path)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--cache", type=Path)
    flags.add_argument("--reader", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(args.binary.resolve())
    meta = json.loads(args.metadata.read_text())
    verify(args.model, meta["q8_0"]["sha256"])
    header = reader_header(args.model) if args.reader else b""
    target = args.target
    target.mkdir()
    counts = target/"ranker.bin"
    with counts.open("wb") as stream:
        stream.write(header)
        stream.flush()
        subprocess.run([binary, "beam-counts", args.data/"fit.txt"], stdout=stream, check=True)
    with counts.open("rb") as stream:
        stream.seek(len(header))
        magic, entries = struct.unpack("<4sI", stream.read(8))
        if magic != b"CWB1":
            raise ValueError("unexpected word table")
    result = dict(model=meta["q8_0"]["sha256"], sources=digest((args.data/"sources.json").read_bytes()),
                  entries=entries, files={}, panels={}, full={}, coverage={})
    if header:
        result["reader_header"] = len(header)
    print("counts", entries, counts.stat().st_size, flush=True)
    jobs = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            rows = list(records(args.data/(panel+".txt")))
            data = prepare(binary, args.model, panel, rows, counts, args.cache, args.reader)
            x, valid, y, _, readings, base = data
            if panel == "dev":
                result["selection"], chosen, full = select(data)
                print(result["selection"], flush=True)
                with counts.open("r+b") as output:
                    output.seek(8+len(header))
                    output.write(struct.pack("<49d", *chosen))
            result["coverage"][panel] = dict(reachable=int((y >= 0).sum()), baseline=int((y == 0).sum()))
            for name, w in (("panels", chosen), ("full", full)):
                lines = render(rows, readings, pick(x, valid, w))
                comparison = compare_reports(rows, base, lines)
                result[name][panel] = comparison
                print(name, panel, comparison["total"]["standalone"]["exact"], comparison["reports"], flush=True)
                if name == "panels":
                    cmd = [binary, "--word-beam", counts, args.model]
                    jobs[panel] = (pool.submit(subprocess.check_output, cmd, input=inputs(rows), text=True), lines)
        for panel, (job, expected) in jobs.items():
            if job.result().splitlines() != expected:
                raise ValueError("native output mismatch on "+panel)
    result["files"][counts.name] = dict(bytes=counts.stat().st_size, sha256=digest(counts.read_bytes()))
    (target/"beam.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
