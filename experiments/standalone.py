"""Fit two small residual classifiers and measure the native pilot on the identical reports."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

from standalone_data import decode
from paired_arabic import fetch


def records(path):
    for line in path.read_text().splitlines():
        name, encoded = line.split("\t")
        yield name, decode(encoded)


def inputs(rows):
    return "".join(" ".join(w for w, _ in row) + "\n" for _, row in rows)


def fit(cmd, rows, extra):
    data = subprocess.check_output(cmd + ["--features"] + extra, input=inputs(rows).encode())
    x = torch.from_numpy(np.frombuffer(data, dtype=np.float32).copy().reshape(-1, 15, 21 + 3*len(extra))).double()
    labels, final = [], []
    for _, row in rows:
        for word, gold in row:
            labels.extend(gold if min(gold) >= 0 and max(gold) > 0 else [-100]*len(word))
            final.extend([False]*(len(word)-1) + [True])
    assert len(labels) == len(x)
    y = torch.tensor(labels)
    weights = []
    for ending in (False, True):
        valid = (torch.tensor(final) == ending) & (y >= 0)
        features, target = x[valid], y[valid]
        # L2 penalized conditional log likelihood, independently for internal and final letters.
        w = torch.zeros(x.shape[-1], dtype=x.dtype, requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")
        def objective():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(features @ w, target, reduction="sum") + 10*w.square().sum()
            loss.backward()
            return loss
        opt.step(objective)
        if not torch.isfinite(w).all():
            raise ValueError("invalid calibration")
        weights.append(w.tolist())
    return weights


def vocabulary(path):
    counts = Counter()
    with path.open() as stream:
        for line in stream:
            for word, labels in decode(line.split("\t")[1]):
                if min(labels) >= 0 and max(labels) > 0:
                    counts[word] += 1
    return counts


def evaluate(cmd, rows, known=None, baseline=None):
    output = subprocess.check_output(cmd, text=True, input=inputs(rows))
    previous = subprocess.check_output(baseline, text=True, input=inputs(rows)) if baseline else None
    return score_outputs(rows, output, known, previous)


def score_outputs(rows, output, known=None, baseline=None):
    from arabic import words
    from eval_arabic import compare
    label = "previous" if baseline is not None else "pilot"
    previous = (baseline if baseline is not None else output).splitlines()
    results = {}
    for (name, row), line, original in zip(rows, output.splitlines(), previous, strict=True):
        if baseline is not None:
            raw, corrected = line.split("\t")
            check, prior = original.split("\t")
            if raw != check:
                raise ValueError("pilot output mismatch")
            line = prior + "\t" + corrected
        prior, trial = (list(words(s)) for s in line.split("\t"))
        data = results.setdefault(name, {label: Counter(), "reports": 0, "standalone": Counter(), "paired": Counter()})
        data["reports"] += 1
        compare(row, prior, data[label])
        compare(row, trial, data["standalone"])
        for (word, gold), (_, a), (_, b) in zip(row, prior, trial, strict=True):
            if min(gold) >= 0 and max(gold) > 0:
                data["paired"]["corrected"] += a != gold == b
                data["paired"]["lost"] += a == gold != b
                data["paired"]["changed"] += a != b
                if known is not None:
                    bucket = ("unseen" if not known[word] else "rare" if known[word] < 5 else "frequent")
                    counts = data.setdefault("frequency", {}).setdefault(bucket, Counter())
                    counts["words"] += 1
                    counts[label] += a == gold
                    counts["standalone"] += b == gold
                    counts["ending_only"] += b[:-1] == gold[:-1] and b[-1] != gold[-1]
                    counts["internal_only"] += b[:-1] != gold[:-1] and b[-1] == gold[-1]
                    counts["both_wrong"] += b[:-1] != gold[:-1] and b[-1] != gold[-1]
    total = {k: sum((v[k] for v in results.values()), Counter()) for k in (label, "standalone", "paired")}
    print(total, flush=True)
    return dict(works=results, total=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("binary")
    parser.add_argument("--retrained", action="store_true")
    parser.add_argument("--patterns", action="store_true")
    parser.add_argument("--network", action="store_true")
    args = parser.parse_args()
    runtime, directory, binary = args.runtime, args.directory, args.binary
    sys.path.insert(0, str(Path(runtime) / "tools/diacritics/train"))
    from devotional import EXPECTED
    torch.set_num_threads(2)
    root = Path(directory)
    pilot = root / "pilot.gguf"
    url = "https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf"
    if args.retrained:
        pilot = root / "standalone-q8_0.gguf"
        if hashlib.sha256(pilot.read_bytes()).hexdigest() != json.loads((root / "neural.json").read_text())["sha256"]:
            raise ValueError("model digest changed")
    else:
        pilot.write_bytes(fetch(url, EXPECTED["pilot"]))
    lex = root / "readings.txt"
    with lex.open("w") as stream:
        subprocess.run([binary, "train", root / "fit.txt"], stdout=stream, check=True)
    cmd = [binary, pilot, lex]
    dev = list(records(root / "dev.txt"))
    extra = []
    prefix = "neural-" if args.retrained else ""
    if args.patterns or args.network:
        path = root / "patterns.bin"
        with path.open("wb") as stream:
            subprocess.run([binary, "patterns", root / "fit.txt"], stdout=stream, check=True)
        extra.append(path)
        prefix += "patterns-"
    if args.network:
        path = root / "network.bin"
        with path.open("wb") as stream:
            subprocess.run([binary, "network", root / "fit.txt"], stdout=stream, check=True)
        extra.append(path)
        prefix += "network-"
    weights = fit(cmd, dev, extra)
    params = root / (prefix + "weights.txt")
    params.write_text("".join(" ".join(map(str, w))+"\n" for w in weights))
    metrics = dict(lexicon_bytes=lex.stat().st_size, fit_reports=len(dev), weights=weights)
    if extra:
        metrics["pattern_bytes"] = extra[0].stat().st_size
    if args.network:
        metrics["network_bytes"] = extra[1].stat().st_size
    known = vocabulary(root / "fit.txt") if args.network and not args.retrained else None
    for name in ("initial", "fresh", "reserve"):
        result = evaluate(cmd + [params] + extra, list(records(root / (name+".txt"))), known)
        metrics[name] = result
        if args.retrained:
            for record in [*result["works"].values(), result["total"]]:
                record["retrained"] = record.pop("pilot")
        report = prefix + "context.json"
        (root / report).write_text(json.dumps(metrics, indent=2)+"\n")
        if args.retrained:
            continue
        expected = {"initial": (6388, 5151), "reserve": (21601, 17451)}
        counts = result["total"]["pilot"]
        if name in expected and (counts["words"], counts["exact"]) != expected[name]:
            raise ValueError("native pilot baseline changed")


if __name__ == "__main__":
    main()
