"""Refit a smaller Arabic word table and select two edit costs on development reports."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import torch

from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_word_beam import DIM, digest, fit, pick, prepare, reader_header, render

# First optimum wins. Prefer the fitted weights when the scores tie.
GRID = (0., .25, -.25, .5, -.5, 1., -1., 2., 4.)
CUTOFF = 12


def prune(raw, header):
    """Filter original CWB1 buckets without changing key order, mapping or count encoding."""
    offset = len(header)
    magic, entries = struct.unpack_from("<4sI", raw, offset)
    if not raw.startswith(header) or magic != b"CWB1":
        raise ValueError("unexpected word table")
    pos = offset+8+8*DIM
    output = bytearray(raw[:pos])
    seen = kept = 0
    for _ in range(65536):
        n, = struct.unpack_from("<I", raw, pos)
        pos += 4
        seen += n
        start = len(output)
        output.extend(bytes(4))
        size = 0
        for _ in range(n):
            begin = pos
            count = raw[pos+6]
            pos += 7
            if count == 255:
                count, = struct.unpack_from("<I", raw, pos)
                pos += 4
            if count >= CUTOFF:
                output.extend(raw[begin:pos])
                size += 1
        struct.pack_into("<I", output, start, size)
        kept += size
    if seen != entries or pos != len(raw) or not 0 < kept < seen:
        raise ValueError("invalid or empty word table")
    struct.pack_into("<I", output, offset+4, kept)
    return output, kept


def penalize(w, internal, ending):
    # Feature 2 counts *all* changes. Feature 3 identifies a last-letter change.
    result = w.copy()
    result[2] -= internal
    result[3] += internal-ending
    return result


def select(x, valid, y, folds):
    votes = []
    for fold in range(5):
        val = folds == fold
        w = fit(x, valid, y, ~val)
        xx, mask, gold = x[val], valid[val], y[val]
        votes.append([[int((pick(xx, mask, penalize(w, a, b)) == gold).sum())
                       for b in GRID] for a in GRID])
    scores = np.sum(votes, axis=0)
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    k = scores.diagonal().argmax()
    result = dict(grid=GRID, folds=votes, neutral=int(scores[0, 0]),
                  shared=GRID[k], shared_exact=int(scores[k, k]),
                  internal=GRID[i], ending=GRID[j], exact=int(scores[i, j]))
    return result, fit(x, valid, y, folds >= 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "binary", "previous", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(args.binary.resolve())
    model, ranker = args.previous/"model.gguf", args.previous/"ranker.bin"
    prior = json.loads((args.previous/"beam.json").read_text())
    verify(model, prior["model"])
    verify(ranker, prior["files"]["ranker.bin"]["sha256"])
    verify(args.data/"sources.json", prior["sources"])
    header = reader_header(model) if prior.get("reader_header") else b""
    raw = ranker.read_bytes()
    offset = len(header)+8
    original = np.frombuffer(raw, dtype="<f8", offset=offset, count=DIM)
    compact, kept = prune(raw, header)
    root = args.target
    root.mkdir()
    tables = {"full": raw, "compact": compact}
    result = dict(model=prior["model"], sources=prior["sources"], previous=prior["files"]["ranker.bin"],
                  cutoff=CUTOFF, variants={})
    weights = {}
    jobs = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for panel in ("dev", "reserve", "initial", "fresh"):
            rows = list(records(args.data/(panel+".txt")))
            for variant, table in tables.items():
                path = root/(variant+".bin")
                if panel == "dev":
                    path.write_bytes(table)
                x, valid, y, folds, readings, base = prepare(
                    binary, model, panel, rows, path, args.cache, bool(header))
                if variant == "full":
                    previous = render(rows, readings, pick(x, valid, original))
                    if compare_reports(rows, base, previous) != prior["panels"][panel]:
                        raise ValueError("published ranking changed on "+panel)
                if panel == "dev":
                    selection, neutral = select(x, valid, y, folds)
                    if variant == "full" and not np.allclose(neutral, original, atol=1e-6, rtol=0):
                        raise ValueError("published coefficients changed")
                    chosen = penalize(neutral, selection["internal"], selection["ending"])
                    weights[variant] = neutral, chosen
                    with path.open("r+b") as output:
                        output.seek(offset)
                        output.write(chosen.astype("<f8").tobytes())
                    result["variants"][variant] = dict(
                        entries=prior["entries"] if variant == "full" else kept, selection=selection,
                        bytes=path.stat().st_size, sha256=digest(path.read_bytes()), panels={}, effect={})
                    print(variant, {k: v for k, v in selection.items() if k != "folds"}, flush=True)
                stats = result["variants"][variant]
                neutral, chosen = weights[variant]
                lines = render(rows, readings, pick(x, valid, chosen))
                cmd = [binary, "--word-beam", path, model]
                jobs.append((panel, variant, pool.submit(subprocess.check_output, cmd,
                                                         input=inputs(rows), text=True), lines))
                unadjusted = render(rows, readings, pick(x, valid, neutral))
                stats["panels"][panel] = compare_reports(rows, previous, lines)
                stats["effect"][panel] = compare_reports(rows, unadjusted, lines)
                print(panel, variant, stats["panels"][panel]["total"], flush=True)
                del x
        for panel, variant, job, expected in jobs:
            if job.result().splitlines() != expected:
                raise ValueError(f"native output mismatch on {variant} {panel}")
    (root/"penalties.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
