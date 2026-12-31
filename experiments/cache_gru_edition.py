"""Measure fitted embedding exports in the native reader on the locked partitions."""
import ctypes
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from evaluate_source_gru import difference
from fit_gru_edition import TARGET, examples, fit, load_reader
from probe_recurrent import native
from reserve_ilam import BOOK
from standalone import inputs, records
from test_mixed import verify
from train_beam_context import digest


def cache(runtime, executable, library, source, extra, trained, reference, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    torch.manual_seed(311247)
    lib = ctypes.CDLL(str(library.resolve()))
    original = load_reader(trained)
    meta = json.loads((source/"joint-cache.json").read_text())
    ilam = json.loads((extra/"ilam.json").read_text())
    verify(source/"joint-cache.json", ilam["cache"])
    verify(extra/"ilam.txt", ilam["labels"])
    verify(trained/"gru-q8_0.gguf", ilam["models"]["gru"])
    for f, name in [(trained/"gru-fit.json", "gru-fit.json"), (extra/"ilam.json", "ilam.json")]:
        verify(f, digest(reference/name))
    reports = {}
    for key in PANELS:
        path = source/(key+".txt")
        verify(path, meta["panels"][key]["labels"])
        reports[key] = list(records(path))
    shared = reports.pop("calibration")
    books = {}
    for rows in reports.values():
        for book, row in rows:
            books.setdefault(book, []).append((book, row))
    if len(books) != 8 or BOOK in books:
        raise ValueError("unexpected work list")
    books[BOOK] = list(records(extra/"ilam.txt"))
    out.mkdir(exist_ok=True, parents=True)
    info = dict(fit=digest(trained/"gru-fit.json"), extra=digest(extra/"ilam.json"),
                checkpoint=digest(trained/"gru.pt"), cache=ilam["cache"], editions={})
    with np.load(trained/"gru-probe.npz") as probe:
        ids = torch.from_numpy(probe["ids"])
    try:
        examples([("missing", [("و", [0])])])
    except ValueError as e:
        if str(e) != "need a pointed sample":
            raise
    else:
        raise ValueError("empty labels accepted")
    for key, sample in [("fixed", shared)]+[(k, v[:len(v)//5]) for k, v in books.items()]:
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            model, stats = fit(original, sample, folder)
            candidate = folder/"gru-q8_0.gguf"
            expected = model(ids, ids.new_full((len(ids),), TARGET)).numpy()
            full = folder/"gru-f32.gguf"
            model.export(full, folder/"gru.pt", "f32")
            for tag, path in (("f32", full), ("q8", candidate)):
                stats[tag] = difference(expected, native(lib, path, ids.numpy(), 15))
            if stats["f32"]["max_abs"] > .002:
                raise ValueError("F32 score mismatch")
            stats["scores"] = {}
            rows = shared+[r for v in books.values() for r in v] if key == "fixed" else books[key]
            data = subprocess.check_output([str(executable.resolve()), "probe-marks", candidate],
                                           input=inputs(rows).encode())
            scores = np.frombuffer(data, "<f4").reshape(-1, 15)
            if len(scores) != sum(len(w) for _, row in rows for w, _ in row) or not np.isfinite(scores).all():
                raise ValueError("invalid native scores")
            offset = 0
            panels = {"calibration": shared, **books} if key == "fixed" else {key: rows}
            for book, panel in panels.items():
                stop = offset+sum(len(w) for _, row in panel for w, _ in row)
                dest = out/(key+"-"+book)
                scores[offset:stop].tofile(dest)
                stats["scores"][book] = digest(dest)
                offset = stop
            if key in (BOOK, "fixed"):
                (out/(key+".gguf")).write_bytes(candidate.read_bytes())
            info["editions"][key] = stats
            print(key, stats["words"], stats["source_norm"], stats["letter_norm"], stats["q8"], flush=True)
    (out/"embeddings.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    cache(*map(Path, sys.argv[1:]))
