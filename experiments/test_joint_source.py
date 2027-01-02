"""Calibrate on two Tashkeela works, then compare frozen settings on separate authors."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from evaluate_joint_letters import GRID, combine, exact, changes
from ichkil_model import DIGESTS, original
from paired_arabic import fetch
from standalone import inputs, records
from standalone_data import INDEX, DIGEST, encode, additional, decode
from pack_joint import packed
from test_joint_letters import compare
from test_mixed import compare_reports, verify
from train_joint_letters import Joint, digest
from transfer_data import TEST, sample


def screen(data, split, tmp, return_keys=False):
    from arabic import keys, prepare
    inventory = {e["id"].split("/")[1]: e for e in json.loads(fetch(INDEX, DIGEST))}
    cache = Path("arabic-cache")
    groups, _ = prepare(cache)
    protected = {k for _, rows in groups.values() for row in rows for k in keys(row)}
    for work in ("tahdhib-al-ahkam-vol-5", *TEST):
        for row in additional(cache, inventory[work]):
            protected.update(keys(row))
    for path in [data/(p+".txt") for p in ("fit", "dev", "initial", "reserve", "fresh")]+[split/"extra.txt"]:
        with path.open() as stream:
            for line in stream:
                protected.update(keys(decode(line.split("\t")[1])))
    stats = {}
    # Protect every passage from the two new test authors before calibration.
    for role, works in (("unseen", ("al-turuq-al-hukmiyya", "ahkam-al-quran")),
                        ("calibration", ("akhlaq-hamalat-al-quran", "kashf-al-asrar"))):
        with (tmp/(role+".txt")).open("w") as stream:
            for name in works:
                e = inventory[name]
                if (e["source"], e["licence"]) != ("tashkeela", "GPL-2.0-only"):
                    raise ValueError("unexpected source")
                rows = list(additional(cache, e))
                counts = Counter()
                for row in sample(rows, protected, 4000, True, counts):
                    print(name, encode(row), sep="\t", file=stream)
                if counts["scored"] < 100:
                    raise ValueError("too little annotation")
                for row in rows:
                    protected.update(keys(row))
                stats[name] = dict(counts, role=role, revision=e["revision"], sha256=e["sha256"])
                print(name, counts, flush=True)
    return (stats, protected) if return_keys else stats


def run(runtime, executable, data, split, full, trained, previous, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    meta = json.loads((trained/"joint-fit.json").read_text())
    old = json.loads((previous/"joint-eval.json").read_text())
    model = full/"model.gguf"
    ranker = full/"ranker.bin"
    verify(model, old["model"])
    verify(ranker, old["full"])
    verify(data/"sources.json", meta["sources"])
    verify(split/"transfer-data.json", meta["split"])
    verify(trained/"joint.bin", old["network"])
    verify(previous/"plain.bin", old["selection"]["plain"]["sha256"])
    net = Joint().load(trained/"joint.bin")
    params = (trained/"joint.bin").read_bytes()
    ichkil = original(Path("."), "q8_0")
    result = dict(previous=digest(previous/"joint-eval.json"), ichkil=DIGESTS["q8_0"], panels={}, grid=GRID)
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        result["sources"] = screen(data, split, tmp)
        target = out/"tashkeela.bin"
        target.write_bytes(packed(params, 0., 0., "t"))
        for panel in ("calibration", "unseen", "transfer"):
            rows = list(records((split if panel == "transfer" else tmp)/(panel+".txt")))
            text = inputs(rows)

            def decode_lines(*args):
                return subprocess.check_output([binary, *args], input=text, text=True).splitlines()

            raw = subprocess.check_output([binary, "beam-scores", ranker, model], input=text.encode())
            base = np.frombuffer(raw, "<f4").reshape(-1, 15)
            aux, error = compare(binary, target, net, text, "t")

            def replay(scores):
                scores.tofile(tmp/"scores")
                return decode_lines("beam-replay", tmp/"scores")

            if panel == "calibration":
                pairs = [(p, c) for p in GRID for c in GRID]
                votes = [exact(rows, replay(combine(base, aux, *pair))) for pair in pairs]
                best = pairs[votes.index(max(votes))]
                target.write_bytes(packed(params, *best, "t"))
                result.update(votes=votes, best=best, sha256=digest(target))
                print(best, votes, flush=True)
            plain = replay(base)
            matched = decode_lines("--joint-letters", target, model)
            if matched != replay(combine(base, aux, *best)):
                raise ValueError("native output differs from replay")
            pilot = decode_lines("--joint-letters", previous/"plain.bin", model)
            same = replay(combine(base, aux, *old["selection"]["plain"]["tested"]))
            report = dict(letters=len(base), max_error=error, base=compare_reports(rows, plain, matched),
                          pilot=compare_reports(rows, pilot, matched), edits=changes(rows, plain, matched),
                          source_only=compare_reports(rows, pilot, same))
            if panel != "calibration":
                reference = decode_lines("--reader-spelling", ichkil)
                report["ichkil"] = compare_reports(rows, reference, matched)
            result["panels"][panel] = report
    (out/"joint-source.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
