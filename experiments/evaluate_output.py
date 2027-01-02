"""Select output regularization on shared development works and compare native decodes."""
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
from evaluate_calibration import read_scores, triples
from evaluate_expanded import replay
from evaluate_joint_letters import exact
from evaluate_joint_profiles import edited_reference, take
from evaluate_reading_votes import BOOK, by_work, labels, read_extra
from fit_gru_edition import load_reader
from output_model import export, parameters
from standalone import inputs
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

GRID = (1024, 256, 64, 16, 4)
BLOCKS = ("first", "second", "third", "pooled")


def read(source, cache, extra, hidden):
    meta = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    stats = json.loads((hidden/"output-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    verify(cache/"pair-cache.json", stats["pair"])
    verify(extra/"ilam.json", stats["extra"])
    panels = read_scores(source, cache, meta, manifest)
    panels["extra"] = read_extra(extra, manifest, meta)
    for name, (_, _, offsets, arrays) in panels.items():
        path = hidden/(name+".bin")
        verify(path, stats["panels"][name]["sha256"])
        x = np.fromfile(path, "<f4").reshape(-1, 207)
        if len(x) != offsets[-1] or not np.isfinite(x).all() or not np.array_equal(x[:, :15], arrays["gru"]):
            raise ValueError("unmatched projection")
        arrays["hidden"] = x
    return panels


def project(panel, delta):
    x = panel[3]["hidden"]
    w = parameters(delta)
    return x[:, :15]+(x[:, 15:]@w[:, :-1].T+w[:, -1])


def correction(binary, sample, penalty):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"features"
        sample[3]["hidden"].tofile(path)
        return subprocess.check_output([binary, "fit-output-cache", str(penalty), path],
                                       input=labels(sample[0]).encode())


def evaluate(runtime, executable, source, cache, extra, hidden, trained, models, prior, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    torch.set_num_threads(1)
    panels = read(source, cache, extra, hidden)
    meta = json.loads((source/"joint-cache.json").read_text())
    stats = json.loads((hidden/"output-cache.json").read_text())
    verify(trained/"gru-fit.json", stats["fit"])
    verify(trained/"gru-q8_0.gguf", stats["model"])
    base = load_reader(trained)
    shared = dict(by_work(panels["calibration"]))
    books = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(panels[tag])}
    if len(shared) != 2 or len(books) != 9 or set(shared) & set(books):
        raise ValueError("different work inventory")
    votes = json.loads((prior/"votes.json").read_text())
    verify(prior/"table.json", votes["table"])
    verify(models/"support.txt", json.loads((prior/"table.json").read_text())["sha256"])
    ranker = models/"adapted/full.bin"
    verify(ranker, meta["adapted"]["table"])
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(cache=digest(hidden/"output-cache.json"), votes=digest(prior/"votes.json"),
                 grid=GRID, selection={}, main={}, samples={})

    def decode(scores, rows):
        return replay(binary, scores, rows, [], dict(raw=False))

    def select(book):
        panel = shared[book]
        n = len(panel[0])//5
        fit, test = take(panel, 0, n), take(panel, n, len(panel[0]))
        rows = test[0]
        counts = []
        for penalty in GRID:
            scores = project(test, correction(binary, fit, penalty))
            counts.append(exact(rows, decode(scores, rows)))
        return dict(words=sum(eligible(row) for _, row in rows), labels=sum(eligible(row) for _, row in fit[0]),
                    original=exact(rows, decode(test[3]["gru"], rows)), counts=counts)

    with ThreadPoolExecutor(max_workers=2) as pool:
        stats["selection"] = dict(zip(shared, pool.map(select, shared), strict=True))
    totals = [sum(x["counts"][i] for x in stats["selection"].values()) for i in range(len(GRID))]
    selected = stats["penalty"] = GRID[totals.index(max(totals))]
    print("selection", totals, selected, flush=True)

    def trial(book, block):
        panel = books[book]
        n = len(panel[0])//5
        a, b = {"main": (0, 1), "first": (0, 1), "second": (1, 2), "third": (2, 3), "pooled": (0, 3)}[block]
        sample = take(panel, a*n, b*n)
        start = (1 if block == "main" else 3)*n
        test = take(panel, start, len(panel[0]))
        rows = test[0]
        text, pointed = inputs(rows), labels(sample[0])
        delta = correction(binary, sample, selected)
        info = dict(labels=sum(eligible(row) for _, row in sample[0]), reports=len(sample[0]),
                    correction=sha256(delta).hexdigest(), bytes=len(delta))
        outputs = dict(ichkil=edited_reference(sample[0], sample[1], test[1])[0])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            profile, data, counts, config, model = (folder/k for k in ("profile", "scores", "support", "votes", "model.gguf"))
            projected = project(panel, delta)
            if block == "main":
                export(base, delta, model)
                info.update(model=digest(model), size=model.stat().st_size)
                native = subprocess.check_output([binary, "probe-marks", model], input=inputs(panel[0]).encode())
                scores = np.frombuffer(native, "<f4").reshape(projected.shape)
                error = np.abs(projected-scores)
                if not np.isfinite(error).all() or error.max() > .001:
                    raise ValueError("folded native scores differ")
                info.update(maximum=float(error.max()), mean=float(error.mean()),
                            changed=int((scores.argmax(1) != projected.argmax(1)).sum()))
                support = subprocess.check_output([binary, "support-scores", models/"support.txt"], input=text.encode())
                counts.write_bytes(support)
                if book == BOOK:
                    probe = folder/"probe.gguf"
                    base.export(probe, trained/"gru.pt", "q8_0", probe=True)
                    wrapper = str(Path(__file__).with_name("restore_arabic.sh").resolve())
                    actual = subprocess.check_output(["bash", wrapper, "fit-output", str(selected), probe], input=pointed.encode())
                    if actual != delta:
                        raise ValueError("live classifier fit differs")
            else:
                scores = projected
            updated = (*panel[:3], dict(panel[3], gru=scores))
            new_fit, new_test = take(updated, a*n, b*n), take(updated, start, len(panel[0]))

            def solo(fit, held, refit):
                if refit:
                    fit[3]["gru"].tofile(data)
                    profile.write_bytes(subprocess.check_output([binary, "fit-solo-cache", data], input=pointed.encode()))
                held[3]["gru"].tofile(data)
                return subprocess.check_output([binary, "solo-replay", profile, data], input=text, text=True).splitlines()

            outputs["base"] = decode(test[3]["gru"], rows)
            outputs["output"] = decode(new_test[3]["gru"], rows)
            outputs["solo"] = solo(sample, test, True)
            outputs["frozen"] = solo(None, new_test, False)
            outputs["refit"] = solo(new_fit, new_test, True)
            if block == "main":
                if outputs["output"] != decode(projected[panel[2][start]:], rows):
                    raise ValueError("projected single-reader output differs")
                if book == BOOK:
                    for command, name in ((["--vowel-spelling", "--final-tanwin", "--base"], "output"),
                                          (["--solo", profile], "refit")):
                        live = subprocess.check_output([binary, *command, model], input=text, text=True).splitlines()
                        if live != outputs[name]:
                            raise ValueError("live single reader differs")
                for name in ("independent", "adapted"):
                    args = [ranker] if name == "adapted" else []
                    ref = votes["models"][name]["local"]
                    triples(sample, name).tofile(data)
                    profile.write_bytes(subprocess.check_output([binary, "fit-stack-cache", *args, data], input=pointed.encode()))
                    verify(profile, ref["works"][book]["stack"])
                    if not args:
                        config.write_text("crisp-votes-1 "+" ".join(map(str, ref["weights"]))+"\n"+pointed)
                        verify(config, ref["works"][book]["profile"])
                    for suffix, held in (("before", test), ("after", new_test)):
                        triples(held, name).tofile(data)
                        cmd = ["stack-replay", profile, *args] if args else ["vote-replay", config, counts, profile]
                        outputs[name+"_"+suffix] = subprocess.check_output([binary, *cmd, data], input=text, text=True).splitlines()
        return book, info, rows, outputs

    with ThreadPoolExecutor(max_workers=3) as pool:
        for block, group in [("main", "eight"), ("main", "extra")]+[(k, "eight") for k in BLOCKS]:
            results = dict(works={}, pairs={})
            lines, rows = defaultdict(list), []
            jobs = [pool.submit(trial, book, block) for book in books if (book == BOOK) == (group == "extra")]
            for job in jobs:
                book, info, held, outputs = job.result()
                results["works"][book] = info
                rows.extend(held)
                for name, output in outputs.items():
                    lines[name].extend(output)
            tests = [("base", "output"), ("solo", "frozen"), ("solo", "refit")]
            if block == "main":
                tests.extend([("independent_before", "independent_after"), ("adapted_before", "adapted_after")])
            for before, after in tests:
                results["pairs"][after] = {k: compare_reports(rows, lines[key], lines[after])
                                            for k, key in (("before", before), ("ichkil", "ichkil"))}
            if block == "main":
                stats["main"][group] = results
            else:
                stats["samples"][block] = results
            print(block, group, {k: exact(rows, lines[k]) for k in lines}, flush=True)
            (out/"output-eval.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
