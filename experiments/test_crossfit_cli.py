"""Reproduce the nine adapted comparisons from pointed reports through the public commands."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from evaluate_joint_letters import exact
from evaluate_reading_votes import labels
from standalone import inputs, records
from train_beam_context import digest
from transfer_data import eligible


def reference(folder):
    old, new = (json.loads((folder/name).read_text()) for name in ("output-eval.json", "crossfit.json"))
    return {book: dict(profile=data["profiles"]["adapted"]["sha256"],
                       correction=old["main"][group]["works"][book]["correction"],
                       exact=panel["pairs"]["adapted"]["before"]["works"][book]["standalone"]["exact"],
                       words=panel["pairs"]["adapted"]["before"]["works"][book]["standalone"]["words"])
            for group, panel in new["main"].items() for book, data in panel["works"].items()}


def check(expected):
    sys.path.insert(0, str(Path("runtime/tools/diacritics/train").resolve()))
    groups = defaultdict(list)
    for path in ("batch/unseen.txt", "batch/transfer.txt", "batch/additional.txt", "ilam/ilam.txt"):
        for book, row in records(Path(path)):
            groups[book].append((book, row))
    if groups.keys() != expected.keys():
        raise ValueError("wrong works")
    results = {}
    base, context, ranker = "adapted/model.gguf", "results/combined.bin", "adapted/full.bin"
    export = [sys.executable, "output_model.py", "runtime", "run"]
    with tempfile.TemporaryDirectory() as work:
        probe = Path(work)/"training-only.gguf"
        subprocess.run([*export, probe, "--probe"], check=True)
        for book, rows in groups.items():
            n = len(rows)//5
            sample, test = rows[:n], rows[n:]
            path = Path(work)/(book+".txt")
            path.write_text(labels(sample))
            out = Path(work)/book
            subprocess.run([sys.executable, "crossfit_output.py", "runtime", "./crispnlp-tashkeel",
                            probe, path, "4", out, "--base", base, "--context", context, "--ranker", ranker],
                           check=True)
            profile, delta, model = out/"edition.profile", out/"output.bin", out/"updated.gguf"
            subprocess.run([*export, model, "--apply", delta], check=True)
            lines = subprocess.check_output(["bash", "restore_arabic.sh", "--stack", profile, context,
                                             ranker, base, model], input=inputs(test), text=True).splitlines()
            result = dict(profile=digest(profile), correction=digest(delta), exact=exact(test, lines),
                          words=sum(eligible(row) for _, row in test))
            if result != expected[book]:
                raise ValueError((book, result, expected[book]))
            print(book, result["exact"], result["words"], flush=True)
            results[book] = result
    return results


if __name__ == "__main__":
    path = Path(sys.argv[1])
    expected = reference(path) if path.is_dir() else json.loads(path.read_text())
    Path(sys.argv[2]).write_text(json.dumps(check(expected), indent=2)+"\n")
