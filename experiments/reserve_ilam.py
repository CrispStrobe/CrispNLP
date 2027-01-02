"""Screen one further work before comparing locked Arabic profiles. Cache scores only."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from cache_joint_panels import PANELS
from ichkil_model import DIGESTS, original
from paired_arabic import fetch
from standalone import inputs, records
from standalone_data import INDEX, DIGEST, decode, encode, additional
from test_mixed import verify
from train_beam_context import digest
from transfer_data import sample

BOOK = "ilam-al-muwaqqiin"


def reserve(runtime, executable, data, expanded, source, sequence, gru, independent, adapted, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import keys
    binary = str(executable.resolve())
    out.mkdir(exist_ok=True, parents=True)
    metadata = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((expanded/"expanded-data.json").read_text())
    verify(data/"sources.json", manifest["sources"])
    if manifest["registry"] != DIGEST or BOOK in manifest["works"]:
        raise ValueError("unexpected source inventory")
    entry, = [e for e in json.loads(fetch(INDEX, DIGEST)) if e["id"].split("/")[1] == BOOK]
    if (entry["source"], entry["licence"], entry["passages"]) != ("tashkeela", "GPL-2.0-only", 29):
        raise ValueError("unexpected source")
    info = dict(registry=DIGEST, revision=entry["revision"], source=entry["sha256"],
                split=digest(expanded/"expanded-data.json"), cache=digest(source/"joint-cache.json"),
                files={}, scores={}, models={})
    path = Path("arabic-cache")
    path.mkdir(exist_ok=True)
    rows = list(additional(path, entry))
    # Only keys which occur in the candidate work are relevant to the intersection.
    candidates = {k for row in rows for k in keys(row)}
    protected = set()
    for tag in PANELS:
        verify(source/(tag+".txt"), metadata["panels"][tag]["labels"])
    files = [data/(p+".txt") for p in ("fit", "dev", "initial", "reserve", "fresh")]
    files += [expanded/"training.txt"]+[source/(tag+".txt") for tag in PANELS]
    for p in files:
        info["files"][p.stem] = digest(p)
        with p.open() as stream:
            for line in stream:
                protected.update(candidates.intersection(keys(decode(line.split("\t")[1]))))
    info["matched_keys"] = len(protected)
    before = protected.copy()
    counts = Counter()
    dest = out/"ilam.txt"
    with dest.open("w") as stream:
        for row in sample(rows, protected, sys.maxsize, True, counts):
            if keys(row) & before:
                raise ValueError("shared text")
            print(BOOK, encode(row), sep="\t", file=stream)
    info["screen"] = dict(counts)
    reports = list(records(dest))
    if len(reports) < 5:
        raise ValueError(f"insufficient reports {counts}")
    text = inputs(reports).encode()
    n = sum(len(w) for _, row in reports for w, _ in row)
    info["labels"] = digest(dest)
    info["letters"] = n
    commands = {"ichkil": ("compare-spelling", original(path, "q8_0")),
                "network": ("joint-scores", sequence/"combined.bin"),
                "gru": ("probe-marks", gru/"gru-q8_0.gguf"),
                "independent": ("probe-marks", independent/"model.gguf"),
                "adapted": ("beam-scores", adapted/"full.bin", adapted/"model.gguf")}
    verify(commands["network"][-1], json.loads((sequence/"sequence-eval.json").read_text())["networks"]["combined"]["sha256"])
    verify(commands["gru"][-1], json.loads((gru/"gru-fit.json").read_text())["q8_0"]["sha256"])
    verify(adapted/"full.bin", metadata["adapted"]["table"])
    for name in ("independent", "adapted"):
        verify(commands[name][-1], metadata[name]["model"])
    for name, args in commands.items():
        info["models"][name] = digest(args[-1])
        target = out/("ilam-"+name)
        blob = subprocess.check_output([binary, *args], input=text)
        if name == "ichkil":
            if len(blob.splitlines()) != len(reports) or info["models"][name] != DIGESTS["q8_0"]:
                raise ValueError("reference mismatch")
        elif len(blob) != 60*n or not np.isfinite(np.frombuffer(blob, "<f4")).all():
            raise ValueError("invalid score matrix")
        target.write_bytes(blob)
        info["scores"][name] = digest(target)
    (out/"ilam.json").write_text(json.dumps(info, indent=2)+"\n")
    print(counts, flush=True)


if __name__ == "__main__":
    reserve(*map(Path, sys.argv[1:]))
