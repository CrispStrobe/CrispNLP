"""Select the second-stage correction on two calibration works and score disjoint suffixes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from cache_dual_fit import BLOCKS, bounds
from cache_joint_panels import PANELS
from dual_fit import build, shrink
from evaluate_expanded import replay
from evaluate_joint_letters import exact
from evaluate_joint_profiles import edited_reference, take
from evaluate_output import correction, project, read
from evaluate_reading_votes import BOOK, by_work, labels
from fit_gru_edition import load_reader
from output_model import export
from standalone import inputs
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

GRID = [(0, 0.)]+[(p, m) for p in (256, 64, 16, 4, 2, 1) for m in (.5, 1.)]
MODES = ("alone", "profile")


def decode(binary, folder, sample, test, scores, mode):
    if mode == "alone":
        return replay(binary, scores[test[0]:], test[1], [], dict(raw=False)), None
    data, profile = folder/"scores", folder/"edition.solo"
    a, b, text = sample
    scores[a:b].tofile(data)
    profile.write_bytes(subprocess.check_output([binary, "fit-solo-cache", data], input=text.encode()))
    scores[test[0]:].tofile(data)
    lines = subprocess.check_output([binary, "solo-replay", profile, data],
                                    input=inputs(test[1]), text=True).splitlines()
    return lines, digest(profile)


def evaluate(runtime, executable, source, pair, extra, hidden, trained, dual, reference, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    torch.set_num_threads(1)
    meta = json.loads((dual/"dual-cache.json").read_text())
    verify(reference, meta["embeddings"])
    verify(pair/"pair-cache.json", meta["pair"])
    parent = json.loads(reference.read_text())
    files = {"gru.pt": parent["checkpoint"], "gru-fit.json": parent["fit"]}
    for name, value in files.items():
        verify(trained/name, value)
    original = load_reader(trained)
    groups = read(source, pair, extra, hidden)
    shared = dict(by_work(groups["calibration"]))
    books = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(groups[tag])}
    if len(shared) != 2 or len(books) != 9 or set(shared) & set(books):
        raise ValueError("unmatched partitions")
    out.mkdir(exist_ok=True, parents=True)

    def inputs_for(book, panel, block):
        record = meta["blocks"][block][book]
        path = dual/(block+"-"+book+".bin")
        verify(path, record["sha256"])
        x = np.fromfile(path, "<f4").reshape(-1, 207)
        a, b = bounds(panel, block)
        if (a, b) != (record["start"], record["stop"]) or len(x) != panel[2][-1] or not np.isfinite(x).all():
            raise ValueError("unmatched second-stage features")
        return (*panel[:3], dict(hidden=x))

    def select(book):
        panel = inputs_for(book, shared[book], "main")
        a, b = bounds(panel, "main")
        sample = take(panel, a, b)
        rows = panel[0][b:]
        counts = {mode: [] for mode in MODES}
        with tempfile.TemporaryDirectory() as work:
            updates = {}
            for penalty, strength in GRID:
                if penalty:
                    if penalty not in updates:
                        updates[penalty] = correction(binary, sample, penalty)
                    scores = project(panel, shrink(updates[penalty], strength))
                else:
                    scores = panel[3]["hidden"][:, :15]
                for mode in MODES:
                    lines, _ = decode(binary, Path(work), (0, panel[2][b], labels(sample[0])),
                                      (panel[2][b], rows), scores, mode)
                    counts[mode].append(exact(rows, lines))
        return dict(words=sum(eligible(row) for _, row in rows), counts=counts)

    with ThreadPoolExecutor(max_workers=2) as pool:
        selection = dict(zip(shared, pool.map(select, shared), strict=True))
    selected = {}
    for mode in MODES:
        totals = [sum(v["counts"][mode][i] for v in selection.values()) for i in range(len(GRID))]
        selected[mode] = GRID[totals.index(max(totals))]
        print(mode, totals, selected[mode], flush=True)
    recipe = out/"dual-recipe.json"
    recipe.write_text(json.dumps(dict(inputs=files, cache=digest(dual/"dual-cache.json"), grid=GRID,
                                      selection=selection, selected=selected), indent=2)+"\n")
    stats = dict(recipe=digest(recipe), hidden=digest(hidden/"output-cache.json"), main={}, samples={})

    def trial(book, block):
        key = "main" if block == "first" else block
        panel = inputs_for(book, books[book], key)
        a, b = bounds(panel, key)
        start = b if block == "main" else 3*(len(panel[0])//5)
        sample = take(panel, a, b)
        rows = panel[0][start:]
        held = (panel[2][start], rows)
        fit_data = (panel[2][a], panel[2][b], labels(sample[0]))
        if b > start:
            raise ValueError("evaluation rows in sample")
        old = books[book]
        outputs = dict(ichkil=edited_reference(sample[0], sample[1], panel[1][start:])[0])
        prior = project(old, correction(binary, take(old, a, b), 4))
        outputs["output"], _ = decode(binary, None, fit_data, held, prior, "alone")
        results = dict(start=start, reports=len(rows), models={})
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            if block == "main":
                checkpoint = dual/("main-"+book+".pt")
                verify(checkpoint, meta["blocks"]["main"][book]["checkpoint"])
                adapted = deepcopy(original)
                adapted.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            for mode in MODES:
                baseline = panel[3]["hidden"][:, :15]
                outputs[mode+"_before"], _ = decode(binary, folder, fit_data, held, baseline, mode)
                penalty, strength = selected[mode]
                delta = shrink(correction(binary, sample, penalty), strength) if penalty else None
                scores = project(panel, delta) if penalty else baseline
                detail = dict(correction=sha256(delta).hexdigest() if penalty else None)
                if block == "main":
                    model = folder/(mode+".gguf")
                    if delta:
                        export(adapted, delta, model)
                    else:
                        adapted.export(model, checkpoint, "q8_0")
                    raw = subprocess.check_output([binary, "probe-marks", model], input=inputs(panel[0]).encode())
                    actual = np.frombuffer(raw, "<f4").reshape(scores.shape)
                    err = np.abs(actual-scores)
                    if not np.isfinite(err).all() or err.max() > .001:
                        raise ValueError("folded export mismatch")
                    detail.update(maximum=float(err.max()), changed=int((actual.argmax(1) != scores.argmax(1)).sum()),
                                  bytes=model.stat().st_size)
                    scores = actual
                outputs[mode], profile = decode(binary, folder, fit_data, held, scores, mode)
                if profile:
                    detail["profile"] = profile
                if block == "main":
                    args = (["--solo", folder/"edition.solo"] if profile else
                            ["--vowel-spelling", "--final-tanwin", "--base"])
                    live = subprocess.check_output([binary, *args, model], input=inputs(rows), text=True)
                    if live.splitlines() != outputs[mode]:
                        raise ValueError("native output differs from replay")
                results["models"][mode] = detail
        return book, results, rows, outputs

    with ThreadPoolExecutor(max_workers=2) as pool:
        for block, group in [("main", "eight"), ("main", "extra")]+[(k, "eight") for k in ("first", *list(BLOCKS)[1:])]:
            jobs = [pool.submit(trial, book, block) for book in books if (book == BOOK) == (group == "extra")]
            result = dict(works={}, pairs={})
            lines, rows = defaultdict(list), []
            for job in jobs:
                book, data, held, outputs = job.result()
                result["works"][book] = data
                rows.extend(held)
                for name, values in outputs.items():
                    lines[name].extend(values)
            for mode in MODES:
                refs = {"embedding": mode+"_before", "ichkil": "ichkil"}
                if mode == "alone":
                    refs["output"] = "output"
                result["pairs"][mode] = {k: compare_reports(rows, lines[key], lines[mode]) for k, key in refs.items()}
            (stats["main"] if block == "main" else stats["samples"])[group if block == "main" else block] = result
            print(block, group, {k: exact(rows, lines[k]) for k in lines}, flush=True)

    # Verify live fitting from the frozen embedding first. Measure a new first-stage
    # training run separately, since CPU reductions can vary across workers.
    panel = books[BOOK]
    _, stop = bounds(panel, "main")
    with tempfile.TemporaryDirectory() as work:
        sample = Path(work)/"sample"
        sample.write_text(labels(panel[0][:stop]))
        saved = Path(work)/"saved"
        saved.mkdir()
        state = dual/("main-"+BOOK+".pt")
        verify(state, meta["blocks"]["main"][BOOK]["checkpoint"])
        shutil.copyfile(state, saved/"embedding.pt")
        (saved/"fit.json").write_text(json.dumps(dict(inputs=files, sample=digest(sample), embedding=digest(state))))
        stats["retrain"] = {}

        def live(target, mode, reuse):
            record = build(runtime, executable, trained, sample, recipe, target, profile=mode=="profile",
                           reuse=reuse, keep_embedding=reuse is None)
            args = (["--solo", target/"edition.solo"] if mode == "profile" else
                    ["--vowel-spelling", "--final-tanwin", "--base"])
            wrapped = ["bash", str(Path(__file__).with_name("restore_arabic.sh").resolve()), *args, target/"reader.gguf"]
            rows = panel[0][stop:]
            lines = subprocess.check_output(wrapped, input=inputs(rows), text=True).splitlines()
            return record, lines, exact(rows, lines)

        fresh = Path(work)/"new-alone"
        for mode in MODES:
            record, lines, hits = live(Path(work)/mode, mode, saved)
            expected = stats["main"]["extra"]["works"][BOOK]["models"][mode]
            if any(record.get(k) != expected.get(k) for k in ("profile", "correction")):
                raise ValueError("live sample fit changed with frozen embeddings")
            if hits != stats["main"]["extra"]["pairs"][mode]["embedding"]["total"]["standalone"]["exact"]:
                raise ValueError("wrapper score changed with frozen embeddings")
            expected["live"] = True
            new, output, score = live(Path(work)/("new-"+mode), mode, None if mode=="alone" else fresh)
            stats["retrain"][mode] = dict(exact=score, changed_lines=sum(x != y for x, y in zip(lines, output, strict=True)),
                                          same_correction=record["correction"] == new["correction"],
                                          same_profile=record.get("profile") == new.get("profile"))
            print(mode, "fresh", stats["retrain"][mode], flush=True)
        for tag, folder in (("saved", saved), ("fresh", fresh)):
            model = deepcopy(original)
            model.load_state_dict(torch.load(folder/"embedding.pt", map_location="cpu", weights_only=True))
            if tag == "saved":
                frozen = model
            else:
                changes = [float((v-frozen.state_dict()[k]).abs().max()) for k, v in model.state_dict().items()]
                stats["retrain"]["max_parameter_difference"] = max(changes)
    (out/"dual-eval.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
