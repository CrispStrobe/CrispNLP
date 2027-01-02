"""Recalibrate on dev, then compare the native word encoder with its frozen predecessor."""
import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from standalone import fit, inputs, records, score_outputs, vocabulary
from train_word_context import SLOTS, windows


def probe(binary, model, data):
    rows = list(islice(windows(data / "dev.txt"), 10))
    ref = np.load(model / "probe.npy", allow_pickle=False)
    reference = np.concatenate([ref[i, :len(row)] for i, (_, row) in enumerate(rows)])
    raw = subprocess.check_output([binary, "probe-words", model / "words.bin"], input=inputs(rows).encode())
    actual = np.frombuffer(raw, dtype="<f4").reshape(reference.shape)
    error = np.abs(actual - reference)
    result = dict(words=len(actual), slots=len(actual)*SLOTS, max_abs=float(error.max()),
                  changes=int((reference.argmax(-1) != actual.argmax(-1)).sum()))
    print("Probe", result, flush=True)
    if not result["max_abs"] < .001 or result["changes"]:
        raise ValueError("word encoder diverged")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("binary")
    args = parser.parse_args()
    data, model, binary = args.data, args.model, args.binary
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    torch.set_num_threads(2)
    if (model / "sources.json").read_bytes() != (data / "sources.json").read_bytes():
        raise ValueError("training split changed")
    training = json.loads((model / "word-training.json").read_text())
    if hashlib.sha256((model / "words.bin").read_bytes()).hexdigest() != training["sha256"]:
        raise ValueError("word encoder digest mismatch")
    metrics = dict(probe=probe(binary, model, data), word_sha256=training["sha256"])
    old = json.loads((model / "patterns-network-context.json").read_text())
    cmd = [binary, model / "pilot.gguf", model / "readings.txt"]
    extra = [model / name for name in ("patterns.bin", "network.bin", "words.bin")]
    baseline = cmd + [model / "patterns-network-weights.txt"] + extra[:2]
    dev = list(records(data / "dev.txt"))
    weights = fit(cmd, dev, extra)
    params = model / "words-weights.txt"
    params.write_text("".join(" ".join(map(str, w))+"\n" for w in weights))
    metrics.update(fit_reports=len(dev), weights=weights)
    known = vocabulary(data / "fit.txt")
    spelling = {}
    trial = cmd + [params] + extra
    for name in ("initial", "fresh", "reserve"):
        rows = list(records(data / (name+".txt")))
        def run(command):
            return subprocess.check_output(command, input=inputs(rows), text=True)
        output = run(trial)
        panel = score_outputs(rows, output, known, run(baseline))
        explicit = run([binary, "--explicit-la"] + trial[1:])
        spelling[name] = score_outputs(rows, explicit, baseline=output)
        for book, work in panel["works"].items():
            if work["previous"] != old[name]["works"][book]["standalone"]:
                raise ValueError(f"{name} {book} predecessor changed")
        metrics[name] = panel
    (model / "explicit-la.json").write_text(json.dumps(spelling, indent=2)+"\n")
    (model / "words-context.json").write_text(json.dumps(metrics, indent=2)+"\n")


if __name__ == "__main__":
    main()
