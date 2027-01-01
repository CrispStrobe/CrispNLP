"""Measure cross-fitted profiles on the same nine works and four sensitivity samples."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_joint_panels import PANELS
from crossfit_output import crossfit, fit
from evaluate_calibration import triples
from evaluate_joint_letters import exact
from evaluate_joint_profiles import edited_reference, take
from evaluate_output import BLOCKS, correction, project, read
from evaluate_reading_votes import BOOK, by_work, labels
from fit_gru_edition import load_reader
from output_model import export
from standalone import inputs
from test_mixed import compare_reports, verify
from train_beam_context import digest


def evaluate(runtime, executable, source, cache, extra, hidden, trained, models, prior, out):
    torch.set_num_threads(1)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    panels = read(source, cache, extra, hidden)
    old = json.loads((prior/"output-eval.json").read_text())
    verify(hidden/"output-cache.json", old["cache"])
    verify(prior/"votes.json", old["votes"])
    votes = json.loads((prior/"votes.json").read_text())
    verify(prior/"table.json", votes["table"])
    verify(models/"support.txt", json.loads((prior/"table.json").read_text())["sha256"])
    ranker = models/"adapted/full.bin"
    verify(ranker, json.loads((source/"joint-cache.json").read_text())["adapted"]["table"])
    verify(trained/"gru-fit.json", json.loads((hidden/"output-cache.json").read_text())["fit"])
    penalty = old["penalty"]
    base = load_reader(trained)
    books = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(panels[tag])}
    stats = dict(prior=digest(prior/"output-eval.json"), main={}, samples={})
    out.mkdir(exist_ok=True, parents=True)

    def trial(book, block, previous):
        panel = books[book]
        n = len(panel[0])//5
        a, b = {"main": (0, 1), "first": (0, 1), "second": (1, 2), "third": (2, 3), "pooled": (0, 3)}[block]
        sample = take(panel, a*n, b*n)
        start = (1 if block == "main" else 3)*n
        test = take(panel, start, len(panel[0]))
        text, pointed = inputs(test[0]), labels(sample[0])
        train, folds = crossfit(binary, sample, penalty)
        delta = correction(binary, sample, penalty)
        if sha256(delta).hexdigest() != previous["works"][book]["correction"]:
            raise ValueError("changed full-sample correction")
        info = dict(folds=folds, profiles={})
        outputs = dict(ichkil=edited_reference(sample[0], sample[1], test[1])[0])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data, profile, config, counts, model = (folder/k for k in ("scores", "profile", "config", "counts", "model.gguf"))
            projected = project(test, delta)
            if block == "main":
                export(base, delta, model)
                raw = subprocess.check_output([binary, "probe-marks", model], input=text.encode())
                values = np.frombuffer(raw, "<f4").reshape(projected.shape)
                error = np.abs(projected-values)
                if not np.isfinite(error).all() or error.max() > .001:
                    raise ValueError("native output differs")
                info["maximum"] = float(error.max())
                counts.write_bytes(subprocess.check_output([binary, "support-scores", models/"support.txt"], input=text.encode()))
            else:
                values = projected
            held = (*test[:3], dict(test[3], gru=values))
            for name in (("solo", "independent", "adapted") if block == "main" else ("solo",)):
                solo = name == "solo"
                args = [ranker] if name == "adapted" else []
                cmd = "fit-solo-cache" if solo else "fit-stack-cache"
                if name == "independent":
                    ref = votes["models"][name]["local"]
                    config.write_text("crisp-votes-1 "+" ".join(map(str, ref["weights"]))+"\n"+pointed)
                    verify(config, ref["works"][book]["profile"])
                for key, source_panel, target in (("before", sample, test), ("after", train, held)):
                    (source_panel[3]["gru"] if solo else triples(source_panel, name)).tofile(data)
                    profile.write_bytes(subprocess.check_output([binary, cmd, *args, data], input=pointed.encode()))
                    if key == "after":
                        info["profiles"][name] = dict(sha256=digest(profile), bytes=profile.stat().st_size)
                    (target[3]["gru"] if solo else triples(target, name)).tofile(data)
                    decoder = (["solo-replay", profile] if solo else ["stack-replay", profile, *args] if args else
                               ["vote-replay", config, counts, profile])
                    lines = subprocess.check_output([binary, *decoder, data], input=text, text=True).splitlines()
                    outputs[name+"_"+key] = lines
                if book == BOOK and solo:
                    probe = folder/"probe.gguf"
                    base.export(probe, trained/"gru.pt", "q8_0", probe=True)
                    path = folder/"pointed"
                    path.write_text(pointed)
                    fit(runtime, executable, probe, path, penalty, folder/"live")
                    if (folder/"live/output.bin").read_bytes() != delta or (folder/"live/edition.solo").read_bytes() != profile.read_bytes():
                        raise ValueError("live profile or correction differs")
                    result = subprocess.check_output([binary, "--solo", profile, model], input=text, text=True)
                    if result.splitlines() != outputs["solo_after"]:
                        raise ValueError("live single Q8 differs")
        return book, info, test[0], outputs

    with ThreadPoolExecutor(max_workers=3) as pool:
        for block, group in [("main", "eight"), ("main", "extra")]+[(k, "eight") for k in BLOCKS]:
            report = dict(works={}, pairs={})
            previous = old["main"][group] if block == "main" else old["samples"][block]
            lines, rows = defaultdict(list), []
            jobs = [pool.submit(trial, book, block, previous) for book in books if (book == BOOK) == (group == "extra")]
            for job in jobs:
                book, info, held, outputs = job.result()
                report["works"][book] = info
                rows.extend(held)
                for key, output in outputs.items():
                    lines[key].extend(output)
            for name in (("solo", "independent", "adapted") if block == "main" else ("solo",)):
                tests = {k: compare_reports(rows, lines[key], lines[name+"_after"])
                         for k, key in (("before", name+"_before"), ("ichkil", "ichkil"))}
                control = previous["pairs"]["refit" if name == "solo" else name+"_after"]
                for key, pair in tests.items():
                    for book, data in pair["works"].items():
                        if data["previous"] != control[key]["works"][book]["previous"]:
                            raise ValueError("baseline changed")
                report["pairs"][name] = tests
            if block == "main":
                stats["main"][group] = report
            else:
                stats["samples"][block] = report
            print(block, group, {k: exact(rows, lines[k]) for k in lines}, flush=True)
            (out/"crossfit.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
