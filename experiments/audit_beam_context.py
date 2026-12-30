"""Partition existing errors by proposal, support and score without choosing another model."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from evaluate_beam_context import GRID, support
from standalone import records
from test_mixed import verify
from train_word_beam import DIM, prepare, reader_header


def absent(gold, base, scores):
    if any(bool(a) != bool(b) for a, b in zip(gold, base, strict=True)):
        return "placement"
    changes = [i for i, (a, b) in enumerate(zip(gold, base)) if a != b]
    if any(base[i] != scores[i].argmax() for i in changes):
        return "spelling"
    if any(gold[i] not in 1+np.argsort(-scores[i, 1:], kind="stable")[:3] for i in changes):
        return "top_three"
    return "beam_width"


def classify(word, readings, known, scores, delta, gold, winners):
    tags = ["".join(format(t, "x") for t in seq) for seq in readings]
    if (word, tags[0]) not in known:
        return "unknown_base"
    # Even arbitrary corrections cannot move the Q8 anchor or unsupported proposals.
    fixed = [i for i, tag in enumerate(tags) if not i or (word, tag) not in known]
    if gold in fixed and max(fixed, key=scores.__getitem__) != gold:
        return "fixed_rival"
    if delta[gold] <= delta[winners[0]]:
        return "wrong_direction"
    return "grid_win" if gold in winners else "no_grid_win"


def test():
    seq = [(1,), (2,), (3,)]
    known = {("w", "1"), ("w", "2")}
    base = np.array([0., 1., .5])
    delta = np.array([0., -3., 0.])
    winners = [1, 2]
    assert classify("w", seq, set(), base, delta, 2, winners) == "unknown_base"
    assert classify("w", seq, known, base, delta, 0, winners) == "fixed_rival"
    assert classify("w", seq, known, base, delta, 2, winners) == "grid_win"
    assert classify("w", seq, known, base, -delta, 2, [1]) == "wrong_direction"
    assert classify("w", seq, known, base, delta*.01, 2, [1]) == "no_grid_win"
    logits = np.array([[0, 4, 3, 2, 1]+[0]*10])
    assert absent([0], (1,), logits) == "placement"
    assert absent([1], (2,), logits) == "spelling"
    assert absent([4], (1,), logits) == "top_three"
    assert absent([2], (1,), logits) == "beam_width"


def main():
    test()
    runtime, data, binary, root, cache, target = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    info = json.loads((root/"evaluation.json").read_text())
    model, table = root/"model.gguf", root/"ranker.bin"
    verify(model, info["model"])
    verify(table, info["sha256"])
    verify(data/"sources.json", json.loads((root/"context.json").read_text())["sources"])
    raw = table.read_bytes()
    header = reader_header(model) if raw.startswith(b"CWR1") else b""
    weights = np.frombuffer(raw, "<f8", offset=len(header)+8, count=DIM)
    known = support(data/"fit.txt")
    result = dict(ranker=info["sha256"], panels={})
    for panel in ("dev", "reserve", "initial", "fresh"):
        reports = list(records(data/(panel+".txt")))
        x, valid, y, _, readings, _ = prepare(str(binary.resolve()), model, panel, reports, table,
                                              cache, bool(header), dimensions=DIM+1)
        raw_scores = np.fromfile(cache/(panel+".bin"), "<f4").reshape(-1, 15)
        scores = np.where(valid, x[:, :, :DIM] @ weights, -np.inf)
        delta = x[:, :, -1]
        # Only record whether a win exists, never a preferred weight for a comparison panel.
        wins = np.stack([(scores+t*delta).argmax(1) for t in GRID], axis=1)
        chosen = GRID.index(info["tested_strength"])
        stats = {}
        n = pos = 0
        for book, row in reports:
            counts = stats.setdefault(book, Counter())
            for word, ref in row:
                logits = raw_scores[pos:pos+len(word)]
                pos += len(word)
                i = n
                n += 1
                if min(ref) < 0 or not max(ref):
                    continue
                if y[i] < 0:
                    counts[absent(ref, readings[i][0], logits)] += 1
                elif y[i] == wins[i, 0]:
                    counts["correct"] += 1
                    counts["lost"] += int(y[i] != wins[i, chosen])
                else:
                    counts[classify(word, readings[i], known, scores[i], delta[i], y[i], wins[i])] += 1
                    counts["recovered"] += int(y[i] == wins[i, chosen])
        for book, counts in stats.items():
            previous = info["panels"][panel]["works"][book]
            if (counts["correct"] != previous["previous"]["exact"] or
                    counts["recovered"] != previous["paired"]["corrected"] or
                    counts["lost"] != previous["paired"]["lost"]):
                raise ValueError("published results changed")
        result["panels"][panel] = dict(works=stats, total=sum(stats.values(), Counter()))
        print(panel, result["panels"][panel]["total"], flush=True)
        del x, delta
    target.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
