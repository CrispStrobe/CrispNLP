"""Measure one Q8 export per edition and the effect on both C++ reader stacks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores, reference, triples
from evaluate_expanded import replay
from evaluate_joint_profiles import edited_reference, take
from evaluate_reading_votes import BOOK, by_work, labels, read_extra, score_reference
from standalone import inputs
from test_edition import apply, digits
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible


def evaluate(runtime, executable, source, cache, extra, embedding, models, prior, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import words
    binary = str(executable.resolve())
    meta = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    previous = json.loads((prior/"votes.json").read_text())
    fits = json.loads((embedding/"embeddings.json").read_text())
    for path, key in [(source/"joint-cache.json", "cache"), (extra/"ilam.json", "extra")]:
        verify(path, fits[key])
    if fits["cache"] != manifest["cache"] or fits["extra"] != previous["extra"]:
        raise ValueError("unmatched inputs")
    verify(prior/"table.json", previous["table"])
    verify(models/"support.txt", json.loads((prior/"table.json").read_text())["sha256"])
    verify(models/"combined.bin", manifest["context"])
    verify(models/"adapted/full.bin", meta["adapted"]["table"])
    for name in ("independent", "adapted"):
        verify(models/name/"model.gguf", meta[name]["model"])
    for key in ("fixed", BOOK):
        verify(embedding/(key+".gguf"), fits["editions"][key]["model"])
    panels = read_scores(source, cache, meta, manifest)
    panels["extra"] = read_extra(extra, manifest, meta)
    shared = panels["calibration"]
    test = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(panels[tag])}
    if set(test) | {"fixed"} != set(fits["editions"]):
        raise ValueError("different work list")
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(prior=digest(prior/"votes.json"), embeddings=digest(embedding/"embeddings.json"), modes={})

    def fitted(key, book, panel):
        path = embedding/(key+"-"+book)
        verify(path, fits["editions"][key]["scores"][book])
        values = np.fromfile(path, "<f4").reshape(-1, 15)
        if values.shape != panel[3]["gru"].shape or not np.isfinite(values).all():
            raise ValueError("invalid GRU scores")
        return (*panel[:3], dict(panel[3], gru=values))

    calibrated = fitted("fixed", "calibration", shared)
    for book, panel in test.items():
        data = subprocess.check_output([binary, "support-scores", models/"support.txt"], input=inputs(panel[0]).encode())
        counts = np.frombuffer(data, "<f4").reshape(-1, 2, 15)
        if len(counts) != panel[2][-1] or not np.isfinite(counts).all():
            raise ValueError("invalid support")
        panel[3]["support"] = counts

    def trial(book, local):
        key = book if local else "fixed"
        mode = "local" if local else "fixed"
        panel = test[book]
        new_panel = fitted(key, book, panel)
        cut = len(panel[0])//5 if local else 0
        old_sample, new_sample = (take(p, 0, cut) for p in (panel, new_panel)) if local else (shared, calibrated)
        old, new = (take(p, cut, len(p[0])) for p in (panel, new_panel))
        rows = old[0]
        sample = old_sample[0]
        if len(sample) != fits["editions"][key]["reports"] or sum(eligible(r) for _, r in sample) != fits["editions"][key]["words"]:
            raise ValueError("unexpected label count")
        text = inputs(rows)
        sample_text = labels(sample)
        info = {}
        outputs = dict(ichkil=edited_reference(sample, old_sample[1], old[1])[0] if local else
                       [r.split("\t")[0] for r in old[1]])
        for suffix, held in (("before", old), ("after", new)):
            outputs["single_"+suffix] = replay(binary, held[3]["gru"], rows, [], dict(raw=False))
        if book == BOOK:
            direct = subprocess.check_output([binary, "--vowel-spelling", "--final-tanwin", "--base",
                                              embedding/(key+".gguf")], input=text, text=True).splitlines()
            if direct != outputs["single_after"]:
                raise ValueError("standalone live output differs")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            train, data, config, counts, stack = (folder/k for k in ("fit", "data", "votes", "counts", "stack"))
            support = old[3]["support"]
            support.tofile(counts)
            for name in ("independent", "adapted"):
                ranker = [models/"adapted/full.bin"] if name == "adapted" else []
                baseline = previous["models"][name][mode]
                if not ranker:
                    weights = baseline["weights"]
                    config.write_text("crisp-votes-1 "+" ".join(map(str, weights))+"\n"+(sample_text if local else ""))
                    verify(config, baseline["works"][book]["profile"])
                command = "fit-stack-cache" if local else "fit-stack-scales-cache"
                info[name] = {}
                for tag, fit_panel, held in (("before", old_sample, old), ("frozen", None, new),
                                             ("refit", new_sample, new)):
                    if fit_panel:
                        triples(fit_panel, name).tofile(train)
                        encoded = subprocess.check_output([binary, command, *ranker, train], input=sample_text, text=True)
                        if not local:
                            encoded = encoded.split("crisp-edition-1")[0]+"crisp-edition-1 0 0\n"
                        stack.write_text(encoded)
                    if tag != "refit":
                        verify(stack, baseline["works"][book]["stack"])
                    x = triples(held, name)
                    x.tofile(data)
                    args = ["stack-replay", stack] if ranker else ["vote-replay", config, counts, stack]
                    lines = subprocess.check_output([binary, *args, *ranker, data], input=text, text=True).splitlines()
                    outputs[name+"_"+tag] = lines
                    if tag == "before":
                        continue
                    logits, raw, edits, _, _ = reference(stack, x, rows)
                    if not ranker:
                        logits = score_reference(rows, logits, support, sample if local else [], weights)
                    base = replay(binary, logits, rows, ranker, dict(raw=raw))
                    for a, b in zip(base, lines, strict=True):
                        for (w, pred), (actual, got) in zip(words(a), words(b), strict=True):
                            if w != actual or digits(got) != apply(w, pred, edits):
                                raise ValueError("score or edit replay differs")
                    info[name][tag] = digest(stack)
                    if book == BOOK:
                        live = ["--stack", stack] if ranker else ["--votes", config, models/"support.txt", stack]
                        result = subprocess.check_output([binary, *live, models/"combined.bin", *ranker,
                                                          models/name/"model.gguf", embedding/(key+".gguf")],
                                                         input=text, text=True).splitlines()
                        if result != lines:
                            raise ValueError("live GGUF outputs differ")
        return book, info, rows, outputs

    with ThreadPoolExecutor(max_workers=3) as pool:
        for mode in ("fixed", "local"):
            modes = stats["modes"][mode] = dict(profiles={})
            for group in ("eight", "extra"):
                gold, outputs = [], defaultdict(list)
                jobs = [pool.submit(trial, book, mode == "local") for book in test if (book == BOOK) == (group == "extra")]
                for job in jobs:
                    book, info, rows, lines = job.result()
                    modes["profiles"][book] = info
                    gold.extend(rows)
                    for key, values in lines.items():
                        outputs[key].extend(values)
                comparisons = modes[group] = {}
                for name in ("single", "independent", "adapted"):
                    for variant in (("after",) if name == "single" else ("frozen", "refit")):
                        key = name+"_"+variant
                        comparisons[key] = {k: compare_reports(gold, outputs[v], outputs[key])
                                            for k, v in (("before", name+"_before"), ("ichkil", "ichkil"))}
                        print(mode, group, key, comparisons[key]["before"]["total"]["standalone"]["exact"], flush=True)
    (out/"edition-eval.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
