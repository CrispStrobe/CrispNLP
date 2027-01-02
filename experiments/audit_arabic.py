"""Audit seen readings and ambiguity for one evaluated Arabic model."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import subprocess
import sys
from standalone import inputs, records
from standalone_data import decode


def inspect(root, model, binary):
    from arabic import words, LABELS
    counts = defaultdict(Counter)
    with (root / "fit.txt").open() as stream:
        for line in stream:
            for word, codes in decode(line.split("\t")[1]):
                if min(codes) >= 0 and max(codes) > 0:
                    counts[word][tuple(codes)] += 1
    result = {}
    cmd = [binary, model / "pilot.gguf", model / "readings.txt", model / "patterns-network-weights.txt",
           model / "patterns.bin", model / "network.bin"]
    for panel in ("initial", "reserve", "fresh"):
        rows = list(records(root / (panel + ".txt")))
        predicted = subprocess.check_output(cmd, input=inputs(rows), text=True)
        stats = defaultdict(Counter)
        errors = Counter()
        for (book, row), line in zip(rows, predicted.splitlines(), strict=True):
            for (w, ref), (word, pred) in zip(row, words(line.split("\t")[1]), strict=True):
                if w != word:
                    raise ValueError("word boundaries changed")
                if min(ref) < 0 or max(ref) == 0:
                    continue
                totals = stats[book]
                options = counts[w]
                totals["words"] += 1
                totals["correct"] += pred == ref
                if pred == ref:
                    continue
                known = tuple(ref) in options
                totals["unseen_form"] += not options
                totals["unseen_reading"] += bool(options) and not known
                totals["known_reading"] += known
                totals["unambiguous_gold"] += known and len(options) == 1
                totals["modal_gold"] += known and options[tuple(ref)] == max(options.values())
                totals["unattested_prediction"] += known and tuple(pred) not in options
                if panel == "reserve" and book.startswith("ibn-qulawayh"):
                    def label(seq):
                        return "".join(ch + LABELS[m] for ch, m in zip(w, seq))
                    errors[(label(pred), label(ref))] += 1
        if errors:
            print("Common disagreements", errors.most_common(24))
        result[panel] = stats
    return result


if __name__ == "__main__":
    runtime, root, model, binary = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime) / "tools/diacritics/train"))
    audit = inspect(Path(root), Path(model), binary)
    (Path(root) / "ambiguity.json").write_text(json.dumps(audit, indent=2)+"\n")
