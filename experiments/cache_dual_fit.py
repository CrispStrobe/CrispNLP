"""Refit edition embeddings and cache each Q8's native classifier input for a second fit."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores
from evaluate_joint_profiles import take
from evaluate_reading_votes import BOOK, by_work, read_extra
from fit_gru_edition import fit, load_reader
from standalone import inputs
from test_mixed import verify
from train_beam_context import digest

BLOCKS = {"main": (0, 1), "second": (1, 2), "third": (2, 3), "pooled": (0, 3)}


def panels(source, cache, extra):
    manifest = json.loads((cache/"pair-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    meta = json.loads((source/"joint-cache.json").read_text())
    groups = read_scores(source, cache, meta, manifest)
    groups["extra"] = read_extra(extra, manifest, meta)
    shared = dict(by_work(groups["calibration"]))
    books = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(groups[tag])}
    if len(shared) != 2 or len(books) != 9 or BOOK not in books or shared.keys() & books.keys():
        raise ValueError("unexpected work list")
    return shared, books


def bounds(panel, block):
    n = len(panel[0])//5
    a, b = BLOCKS[block]
    return a*n, b*n


def cache(runtime, executable, source, pair, extra, trained, reference, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    meta = json.loads(reference.read_text())
    for path, key in [(trained/"gru.pt", "checkpoint"), (trained/"gru-fit.json", "fit"),
                      (extra/"ilam.json", "extra"), (source/"joint-cache.json", "cache")]:
        verify(path, meta[key])
    shared, books = panels(source, pair, extra)
    base = load_reader(trained)
    out.mkdir(exist_ok=False, parents=True)
    stats = dict(embeddings=digest(reference), pair=digest(pair/"pair-cache.json"), blocks={})
    for block in BLOCKS:
        results = stats["blocks"][block] = {}
        for book, panel in (shared | books).items():
            if block != "main" and (book in shared or book == BOOK):
                continue
            start, stop = bounds(panel, block)
            sample = take(panel, start, stop)[0]
            key = out/(block+"-"+book)
            with tempfile.TemporaryDirectory() as work:
                folder = Path(work)
                model, info = fit(base, sample, folder)
                probe = folder/"probe.gguf"
                model.export(probe, folder/"gru.pt", "q8_0", probe=True)
                payload = inputs(panel[0]).encode()
                raw = subprocess.check_output([binary, "probe-output", probe], input=payload)
                values = np.frombuffer(raw, "<f4").reshape(-1, 207)
                if len(values) != panel[2][-1] or not np.isfinite(values).all():
                    raise ValueError("invalid native feature rows")
                logits = values[:, :15]
                if block == "main" and book in books:
                    previous = meta["editions"][book]
                    if previous["words"] != info["words"] or previous["reports"] != len(sample):
                        raise ValueError("embedding split changed")
                    # Identical parent logits are needed for paired comparisons.
                    if hashlib.sha256(logits.tobytes()).hexdigest() != previous["scores"][book]:
                        raise ValueError("embedding logits changed")
                else:
                    actual = subprocess.check_output([binary, "probe-marks", folder/"gru-q8_0.gguf"], input=payload)
                    if actual != logits.tobytes():
                        raise ValueError("probe changed classifier logits")
                rebuilt = values[:, 15:] @ model.head.marks.weight.numpy().T + model.head.marks.bias.numpy()
                error = np.abs(rebuilt-logits)
                if not np.isfinite(error).all() or error.max() > .001:
                    raise ValueError("wrong classifier projection")
                key.with_suffix(".bin").write_bytes(raw)
                if block == "main":
                    torch.save(model.state_dict(), key.with_suffix(".pt"))
                results[book] = dict(start=start, stop=stop, labels=info["words"], positions=len(values),
                                     sha256=digest(key.with_suffix(".bin")), maximum=float(error.max()),
                                     changed=int((rebuilt.argmax(1) != logits.argmax(1)).sum()))
                if block == "main":
                    results[book]["checkpoint"] = digest(key.with_suffix(".pt"))
                print(block, book, info["words"], float(error.max()), flush=True)
        (out/"dual-cache.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
