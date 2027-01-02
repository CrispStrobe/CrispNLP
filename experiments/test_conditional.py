"""Compare guarded single-file decoding and vowel choice at fixed positions."""
from collections import Counter
import ctypes
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from evaluate_recurrent import PANELS
from standalone import inputs, records
from test_attention import accuracy, check_block, check_joint, check_windows
from test_mixed import check_statistics, compare_reports, verify


def fixed_positions(lines, scores):
    """Use only the incumbent's rendered mark mask and the challenger's nonempty ranks."""
    from arabic import LABELS, words
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    choices = (1+scores[:, 1:].argmax(1)).tolist()
    offset = 0
    output = []
    for line in lines:
        result = []
        for word, mask in words(line):
            labels = choices[offset:offset+len(word)]
            offset += len(word)
            result.append("".join(c+(LABELS[label] if mark else "")
                                  for c, mark, label in zip(word, mask, labels, strict=True)))
        output.append(" ".join(result))
    if offset != len(scores):
        raise ValueError("misaligned score stream")
    return output


def rank_coverage(rows, lines, scores):
    """Count attainable words if a reranker could select the correct nonempty label."""
    from arabic import words
    counts = Counter()
    offset = 0
    ranks = np.argsort(-scores[:, 1:], axis=1, kind="stable")[:, :3]+1
    for (_, row), line in zip(rows, lines, strict=True):
        for (word, ref), (rendered, tags) in zip(row, words(line), strict=True):
            candidates = ranks[offset:offset+len(word)]
            offset += len(word)
            if word != rendered:
                raise ValueError("word alignment changed")
            if min(ref) < 0 or not max(ref):
                continue
            counts["words"] += 1
            if any(bool(a) != bool(b) for a, b in zip(ref, tags, strict=True)):
                continue
            counts["same_mask"] += 1
            required = [next((i for i, label in enumerate(options) if label == mark), 3)
                        for mark, options in zip(ref, candidates, strict=True) if mark]
            counts["top1"] += int(max(required) == 0)
            counts["one_swap"] += int(sum(required) <= 1)
            counts["top2"] += int(max(required) < 2)
            counts["top3"] += int(max(required) < 3)
    if offset != len(scores):
        raise ValueError("rank alignment changed")
    return counts


def check_positions():
    from arabic import LABELS
    scores = np.zeros((4, len(LABELS)))
    scores[:, 0] = 100
    scores[range(4), [2, 1, 3, 4]] = 10
    lines = ["ب"+LABELS[1]+"ت ب", "ت"+LABELS[2]]
    if fixed_positions(lines, scores) != ["ب"+LABELS[2]+"ت ب", "ت"+LABELS[4]]:
        raise ValueError("incorrect fixed positions")
    rows = [("a", [("بت", [2, 0]), ("ب", [1])]), ("b", [("ت", [1])])]
    counts = rank_coverage(rows, lines, scores)
    if counts != dict(words=3, same_mask=2, top1=1, one_swap=2, top2=2, top3=2):
        raise ValueError("incorrect alternative ranks")


def main():
    runtime, directory, source, baseline, metadata, model, library, binary, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import LABELS
    torch.set_num_threads(2)
    lib = ctypes.CDLL(str(Path(library).resolve()))
    check_positions()
    check_statistics()
    check_windows()
    check_joint()
    prior = json.loads(Path(metadata).read_text())
    folder = Path(model)
    train = json.loads((folder/"attention.json").read_text())
    if prior["joint"] != "mixed-pilot" or train["joint"] != "conditional":
        raise ValueError("unexpected models")
    for key in ("source", "pilot", "counts", "placement", "reference_fraction_internal", "endings_restored"):
        if prior[key] != train[key]:
            raise ValueError(f"unmatched {key}")
    if prior.get("seed", 291231) != train["seed"]:
        raise ValueError("unmatched seeds")
    verify(Path(source), prior["source"])
    verify(Path(baseline), prior["q8_0"]["sha256"])
    verify(folder/"pilot.gguf", prior["pilot"])
    for kind in ("f32", "q8_0"):
        verify(folder/("attention-"+kind+".gguf"), train[kind]["sha256"])
    candidate = folder/"attention-q8_0.gguf"
    report = dict(baseline=prior["q8_0"]["sha256"], candidate=train["q8_0"]["sha256"],
                  probe=check_block(lib), precision=accuracy(lib, folder, Path(source), train),
                  panels={}, fixed={}, ranks={})
    print(report["precision"], flush=True)
    if "seed" in prior:
        # A newly trained baseline also needs the full precision check.
        base = Path(metadata).parent
        verify(base/"pilot.gguf", prior["pilot"])
        verify(base/"attention-f32.gguf", prior["f32"]["sha256"])
        verify(base/"attention-q8_0.gguf", prior["q8_0"]["sha256"])
        report["baseline_precision"] = accuracy(lib, base, Path(source), prior)
    for panel in ("dev", *PANELS):
        rows = list(records(Path(directory)/(panel+".txt")))
        bare = inputs(rows)

        def run(path):
            cmd = [binary, "--vowel-spelling", "--final-tanwin", "--base", path]
            return subprocess.check_output(cmd, input=bare, text=True).splitlines()

        previous = run(baseline)
        direct = run(candidate)
        raw = subprocess.check_output([binary, "probe-marks", candidate], input=bare.encode())
        scores = np.frombuffer(raw, dtype=np.float32).reshape(-1, len(LABELS))
        report["ranks"][panel] = rank_coverage(rows, previous, scores)
        for key, lines in (("panels", direct), ("fixed", fixed_positions(previous, scores))):
            comparison = compare_reports(rows, previous, lines)
            if key == "fixed" and report["ranks"][panel]["top1"] != comparison["total"]["standalone"]["exact"]:
                raise ValueError("inconsistent fixed-position predictions")
            report[key][panel] = comparison
            print(panel, key, comparison["total"]["standalone"]["exact"], comparison["reports"], flush=True)
    Path(target).write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
