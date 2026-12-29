"""Compare mixed supervision to the guided single-file decoder."""
from collections import Counter, defaultdict
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from evaluate_recurrent import PANELS, paired
from standalone import inputs, records
from test_attention import accuracy, check_block, check_joint, check_windows


def changes(reports):
    """Resample whole reports in pairs, keeping the number from each book fixed."""
    rng = np.random.default_rng(291234)
    wins = losses = 0
    draws = np.zeros((10000, 2), dtype=np.int64)
    for book in sorted(reports):
        values = np.asarray(reports[book], dtype=np.int64)
        wins += int((values[:, 1] > 0).sum())
        losses += int((values[:, 1] < 0).sum())
        for batch in np.array_split(draws, 20):
            indices = rng.integers(len(values), size=(len(batch), len(values)))
            batch += values[indices].sum(axis=1)
    if np.any(draws[:, 0] == 0):
        raise ValueError("empty bootstrap sample")
    bounds = np.quantile(100*draws[:, 1]/draws[:, 0], [.025, .975])
    return dict(better=wins, worse=losses, tied=sum(map(len, reports.values()))-wins-losses,
                delta_pp_95=bounds.round(4).tolist())


def errors(counts, ref, tags):
    internal = tags[:-1] != ref[:-1]
    ending = tags[-1] != ref[-1]
    placement = any(bool(a) != bool(b) for a, b in zip(ref, tags, strict=True))
    choice = any(a and b and a != b for a, b in zip(ref, tags, strict=True))
    counts["internal_only"] += internal and not ending
    counts["ending_only"] += ending and not internal
    counts["both"] += internal and ending
    counts["placement_only"] += placement and not choice
    counts["choice_only"] += choice and not placement
    counts["both_types"] += choice and placement


def compare_reports(rows, original, candidate):
    from arabic import words
    comparison = paired(rows, original, candidate)
    reports = defaultdict(list)
    for (book, row), a, b in zip(rows, original, candidate, strict=True):
        counts = comparison["works"][book].setdefault("errors", dict(previous=Counter(), standalone=Counter()))
        n = delta = 0
        for (w, ref), (u, before), (v, after) in zip(row, words(a), words(b), strict=True):
            if not u == v == w:
                raise ValueError("unexpected word alignment")
            if min(ref) < 0 or not max(ref):
                continue
            n += 1
            delta += int(after == ref)-int(before == ref)
            errors(counts["previous"], ref, before)
            errors(counts["standalone"], ref, after)
        reports[book].append((n, delta))
    comparison["reports"] = changes(reports)
    return comparison


def check_statistics():
    identical = changes({"a": [(1, 0), (3, 0)]})
    if identical != dict(better=0, worse=0, tied=2, delta_pp_95=[0., 0.]):
        raise ValueError("identical report bootstrap")
    if changes({"a": [(4, -1)], "b": [(6, 2)]})["delta_pp_95"] != [10., 10.]:
        raise ValueError("book weights changed")
    counts = Counter()
    errors(counts, [2, 1], [0, 3])
    if counts["both"] != 1 or counts["both_types"] != 1 or sum(counts.values()) != 2:
        raise ValueError("error categories")


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"wrong weights for {path.name}")


def main():
    runtime, directory, source, guided, metadata, library, binary, target, *models = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    torch.set_num_threads(2)
    lib = ctypes.CDLL(str(Path(library).resolve()))
    check_statistics()
    check_windows()
    check_joint()
    probe = check_block(lib)
    prior = json.loads(Path(metadata).read_text())
    if prior.get("joint") != "placement":
        raise ValueError("expected the pilot-guided baseline")
    verify(Path(guided), prior["q8_0"]["sha256"])
    verify(Path(source), prior["source"])
    report = {}
    if not models:
        raise ValueError("expected at least one model directory")
    paths = {}
    for folder in models:
        data = Path(folder)
        train = json.loads((data/"attention.json").read_text())
        name = train["joint"]
        if name in paths or name not in ("internal", "mixed", "mixed-pilot"):
            raise ValueError("unexpected or repeated experiment")
        if any(train[k] != prior[k] for k in ("pilot", "source", "counts")):
            raise ValueError("unexpected training metadata")
        verify(data/"pilot.gguf", prior["pilot"])
        for dtype in ("f32", "q8_0"):
            verify(data/("attention-"+dtype+".gguf"), train[dtype]["sha256"])
        paths[name] = data/"attention-q8_0.gguf"
        precision = accuracy(lib, data, Path(source), train)
        report[name] = dict(probe=probe, precision=precision, panels={},
                            baseline=prior["q8_0"]["sha256"], candidate=train["q8_0"]["sha256"])
        print(name, precision, flush=True)
    for panel in ("dev", *PANELS):
        rows = list(records(Path(directory)/(panel+".txt")))
        bare = inputs(rows)

        def run(path):
            cmd = [binary, "--vowel-spelling", "--base", path]
            return subprocess.check_output(cmd, input=bare, text=True).splitlines()

        baseline = run(guided)
        for name, path in paths.items():
            comparison = compare_reports(rows, baseline, run(path))
            report[name]["panels"][panel] = comparison
            print(name, panel, comparison["total"]["standalone"]["exact"], comparison["reports"], flush=True)
    Path(target).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
