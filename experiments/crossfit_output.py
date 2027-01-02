"""Fit calibration on out-of-fold predictions, then train one deployable output layer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from evaluate_output import correction, project
from evaluate_reading_votes import labels
from fit_gru_edition import pointed_reports
from standalone import inputs
from train_beam_context import digest
from transfer_data import eligible


def subset(sample, ids):
    rows, _, offsets, arrays = sample
    return ([rows[i] for i in ids], None, None,
            {"hidden": np.concatenate([arrays["hidden"][offsets[i]:offsets[i+1]] for i in ids])})


def crossfit(binary, sample, penalty):
    rows, _, offsets, arrays = sample
    if len(rows) < 2:
        raise ValueError("cross-fitting requires at least two reports")
    folds = min(3, len(rows))
    records = []
    values = np.full((len(arrays["hidden"]), 15), np.nan, np.float32)
    for k in range(folds):
        held = list(range(k, len(rows), folds))
        train = [i for i in range(len(rows)) if i % folds != k]
        split = subset(sample, train)
        update = correction(binary, split, penalty)
        predictions = project(subset(sample, held), update)
        pos = 0
        for i in held:
            a, b = offsets[i:i+2]
            if np.isfinite(values[a:b]).any():
                raise ValueError("duplicate validation prediction")
            values[a:b] = predictions[pos:pos+b-a]
            pos += b-a
        if pos != len(predictions):
            raise ValueError("wrong validation count")
        records.append(dict(held=held, train_words=sum(eligible(row) for _, row in split[0]),
                            validation_words=sum(eligible(rows[i][1]) for i in held),
                            correction=sha256(update).hexdigest()))
    if not np.isfinite(values).all():
        raise ValueError("missing validation predictions")
    return (*sample[:3], dict(arrays, gru=values)), records


def fit(runtime, executable, probe, pointed, penalty, out, *, base=None, context=None, ranker=None):
    if (base is None) != (context is None) or (ranker is not None and base is None):
        raise ValueError("a stack requires both --base and --context")
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    rows = list(pointed_reports(pointed))
    offsets = np.cumsum([0]+[sum(len(w) for w, _ in row) for _, row in rows])
    text = inputs(rows).encode()
    data = subprocess.check_output([binary, "probe-output", probe], input=text)
    features = np.frombuffer(data, "<f4").reshape(-1, 207)
    if len(features) != offsets[-1] or not np.isfinite(features).all():
        raise ValueError("invalid native features")
    sample = (rows, None, offsets, dict(hidden=features))
    held, splits = crossfit(binary, sample, penalty)
    with tempfile.TemporaryDirectory() as work:
        scores = Path(work)/"scores"
        values = held[3]["gru"]
        command = ["fit-solo-cache"]
        if base is not None:
            def read_scores(*args):
                raw = subprocess.check_output([binary, *args], input=text)
                scores = np.frombuffer(raw, "<f4").reshape(-1, 15)
                if scores.shape != values.shape or not np.isfinite(scores).all():
                    raise ValueError("invalid stack scores")
                return scores

            first = (read_scores("beam-scores", ranker, base) if ranker is not None
                     else read_scores("probe-marks", base))
            network = read_scores("joint-scores", context)
            values = np.stack((first, values, network), axis=1).astype("<f4")
            command = ["fit-stack-cache"]
            if ranker is not None:
                command.append(ranker)
        values.tofile(scores)
        profile = subprocess.check_output([binary, *command, scores], input=labels(rows).encode())
    update = correction(binary, sample, penalty)
    out.mkdir(parents=True, exist_ok=False)
    (out/"output.bin").write_bytes(update)
    (out/("edition.solo" if base is None else "edition.profile")).write_bytes(profile)
    info = dict(probe=digest(probe), penalty=penalty, folds=splits, correction=sha256(update).hexdigest(),
                profile=sha256(profile).hexdigest())
    if base is not None:
        info["stack"] = dict(base=digest(base), context=digest(context),
                             ranker=digest(ranker) if ranker is not None else None)
    (out/"crossfit.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "executable", "probe", "pointed"):
        parser.add_argument(key, type=Path)
    parser.add_argument("penalty", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, help="first reader GGUF for a stacked profile")
    parser.add_argument("--context", type=Path, help="joint context model for a stacked profile")
    parser.add_argument("--ranker", type=Path, help="optional word ranker for the first reader")
    args = parser.parse_args()
    if bool(args.base) != bool(args.context) or (args.ranker and not args.base):
        parser.error("a stack requires both --base and --context")
    fit(**vars(args))
