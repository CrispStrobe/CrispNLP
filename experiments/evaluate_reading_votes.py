"""Select evidence strengths on the original two calibration works and score nine other works."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores, reference, triples
from evaluate_joint_letters import exact
from evaluate_joint_profiles import edited_reference, take
from reserve_ilam import BOOK
from standalone import inputs, records
from test_edition import pointed
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

GRID = (0., .125, .25, .5, 1., 2.)
ZERO = (0.,)*8


def read_extra(folder, manifest, meta):
    record = json.loads((folder/"ilam.json").read_text())
    if record["cache"] != manifest["cache"] or record["models"] != dict(
            independent=meta["independent"]["model"], adapted=meta["adapted"]["model"],
            gru=manifest["model"], network=manifest["context"], ichkil=meta["ichkil"]):
        raise ValueError("unmatched reader")
    verify(folder/"ilam.txt", record["labels"])
    rows = list(records(folder/"ilam.txt"))
    refs, arrays = [], {}
    offsets = np.cumsum([0]+[sum(len(w) for w, _ in row) for _, row in rows])
    for key, digest_value in record["scores"].items():
        path = folder/("ilam-"+key)
        verify(path, digest_value)
        if key == "ichkil":
            refs = path.read_text().splitlines()
        else:
            arrays[key] = np.fromfile(path, "<f4").reshape(-1, 15)
            if len(arrays[key]) != offsets[-1] or not np.isfinite(arrays[key]).all():
                raise ValueError("invalid extra scores")
    if len(refs) != len(rows) or {k for k, _ in rows} != {BOOK}:
        raise ValueError("invalid extra reports")
    return rows, refs, offsets, arrays


def by_work(panel):
    books = defaultdict(list)
    for i, (book, _) in enumerate(panel[0]):
        books[book].append(i)
    for book, ids in books.items():
        if ids != list(range(ids[0], ids[-1]+1)) or len(ids) < 5:
            raise ValueError("invalid report partition")
        yield book, take(panel, ids[0], ids[-1]+1)


def labels(rows):
    return unicodedata.normalize("NFC", pointed(rows))


def score_reference(rows, base, support, sample, weights):
    # Reconstruct the document signal independently, summing only OTHER reports.
    unique = defaultdict(list)
    known = {}
    words = []
    pos = 0
    x = base.astype(np.float64)
    prob = np.exp(x-x.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    for report, (_, row) in enumerate(rows):
        for word, _ in row:
            part = slice(pos, pos+len(word))
            words.append((report, word, part))
            unique[word].append((report, part))
            pos += len(word)
    for _, row in sample:
        for word, tags in row:
            if min(tags) < 0:
                continue
            if word not in known:
                known[word] = np.zeros((len(word), 15))
            known[word][np.arange(len(word)), tags] += 1
    additions = np.zeros_like(x)
    for report, word, part in words:
        outside = sum((prob[j] for i, j in unique[word] if i != report), np.zeros_like(x[part]))
        evidence = (support[part, 0], support[part, 1], outside, known.get(word))
        for index, counts in enumerate(evidence):
            if counts is None:
                continue
            v = np.asarray(counts[:, 1:], np.float64)
            a = np.log1p(v/(.5+.02*v.sum(1, keepdims=True)))
            a[:-1] *= weights[index]
            a[-1] *= weights[index+4]
            additions[part, 1:] += a
    marks = x[:, 1:]
    y = marks+additions[:, 1:]
    marks[:] = marks.max(1, keepdims=True)+(y-y.max(1, keepdims=True))
    return x.astype("<f4")


def study(runtime, executable, source, cache, extra, table, models, prior, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    meta = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    verify(table, json.loads((prior/"table.json").read_text())["sha256"])
    baseline = json.loads((prior/"calibration.json").read_text())
    if digest(cache/"pair-cache.json") != baseline["cache"]:
        raise ValueError("reader score cache changed")
    out.mkdir(exist_ok=True, parents=True)
    info = dict(prior=digest(prior/"calibration.json"), table=digest(prior/"table.json"),
                extra=digest(extra/"ilam.json"), grid=GRID, models={})
    panels = read_scores(source, cache, meta, manifest)
    panels["extra"] = read_extra(extra, manifest, meta)
    for panel in panels.values():
        data = subprocess.check_output([binary, "support-scores", table], input=inputs(panel[0]).encode())
        counts = np.frombuffer(data, "<f4").reshape(-1, 2, 15)
        if len(counts) != panel[2][-1] or not np.isfinite(counts).all():
            raise ValueError("invalid support")
        panel[3]["support"] = counts
    shared = panels["calibration"]
    train = dict(by_work(shared))
    test = {name: part for key in (*PANELS[1:], "extra") for name, part in by_work(panels[key])}
    if len(train) != 2 or len(test) != 9 or set(train) & set(test):
        raise ValueError("changed work inventory")
    for name in ("independent", "adapted"):
        verify(models/name/"model.gguf", meta[name]["model"])
    verify(models/"gru-q8_0.gguf", manifest["model"])
    verify(models/"combined.bin", manifest["context"])
    verify(models/"adapted/full.bin", meta["adapted"]["table"])

    def run(name, local):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            ranker = [models/"adapted/full.bin"] if name == "adapted" else []
            live = [models/"combined.bin", *ranker, models/name/"model.gguf", models/"gru-q8_0.gguf"]

            def prepare(book, panel):
                root = folder/book
                root.mkdir()
                cut = len(panel[0])//5 if local else 0
                sample = take(panel, 0, cut) if local else shared
                held = take(panel, cut, len(panel[0]))
                stack, scores, counts, config = (root/k for k in ("stack", "scores", "support", "votes"))
                source_rows, rows = sample[0], held[0]
                text = inputs(rows)
                triples(sample, name).tofile(root/"sample")
                command = "fit-stack-cache" if local else "fit-stack-scales-cache"
                saved = subprocess.check_output([binary, command, *ranker, root/"sample"], text=True, input=labels(source_rows))
                if not local:
                    saved = saved.split("crisp-edition-1")[0]+"crisp-edition-1 0 0\n"
                stack.write_text(saved)
                previous = baseline["models"][name]
                if not local:
                    verify(stack, previous["profile"]["scales"]["sha256"])
                elif book in previous["works"]:
                    verify(stack, previous["works"][book]["full"]["sha256"])
                data = triples(held, name)
                data.tofile(scores)
                support = held[3]["support"]
                support.tofile(counts)
                sample_text = labels(source_rows) if local else ""
                stats = dict(labeled=sum(eligible(row) for _, row in source_rows), reports=len(source_rows),
                             stack=digest(stack))
                prior_lines = subprocess.check_output([binary, "stack-replay", stack, *ranker, scores],
                                                      input=text, text=True).splitlines()
                ref = edited_reference(source_rows, sample[1], held[1])[0] if local else [
                    r.split("\t")[0] for r in held[1]]

                def decode(weights, check=False):
                    config.write_text("crisp-votes-1 "+" ".join(map(str, weights))+"\n"+sample_text)
                    args = [config, counts, stack, *ranker, scores]
                    lines = subprocess.check_output([binary, "vote-replay", *args], input=text, text=True).splitlines()
                    if check:
                        raw = subprocess.check_output([binary, "vote-scores", *args], input=text.encode())
                        actual = np.frombuffer(raw, "<f4").reshape(-1, 15)
                        base = reference(stack, data, rows)[0]
                        expected = score_reference(rows, base, support, source_rows if local else [], weights)
                        delta = np.abs(actual-expected)
                        if not np.isfinite(delta).all() or delta.max() > .0001:
                            raise ValueError(f"vote score mismatch {delta.max()}")
                        if np.any((actual.argmax(1) == 0) != (base.argmax(1) == 0)):
                            raise ValueError("raw mark placement changed")
                        stats.update(profile=digest(config), max_error=float(delta.max()),
                                     mean_error=float(delta.mean()), letters=len(base),
                                     changed=int((actual.argmax(1) != base.argmax(1)).sum()))
                        if book == BOOK:
                            # Supply the entire document to the live path so peer votes agree.
                            native = subprocess.check_output([binary, "--votes", config, table, stack, *live],
                                                             text=True, input=text).splitlines()
                            if native != lines:
                                raise ValueError("live decoding differs")
                    return lines

                if decode(ZERO) != prior_lines:
                    raise ValueError("zero weights changed decoding")
                return rows, prior_lines, ref, stats, decode

            tuning = [prepare(k, p) for k, p in train.items()]
            def count(w):
                return sum(exact(rows, decode(w)) for rows, _, _, _, decode in tuning)
            weights = list(ZERO)
            initial = best = count(weights)
            steps = []
            for j in (0, 1, 2, 3, 4, 5, 6, 7):
                if not local and j%4 == 3:
                    continue
                votes = [best]
                for strength in GRID[1:]:
                    proposal = weights.copy()
                    proposal[j] = strength
                    votes.append(count(proposal))
                weights[j] = GRID[votes.index(max(votes))]
                best = max(votes)
                steps.append(dict(index=j, votes=votes))
            print(name, local, initial, best, weights, flush=True)
            result = dict(start=initial, selected=best, search=steps, weights=weights,
                          tuning=sum(eligible(row) for rows, *_ in tuning for _, row in rows), works={})
            for group in ("eight", "extra"):
                gold, outputs = [], defaultdict(list)
                for book, panel in test.items():
                    if (book == BOOK) != (group == "extra"):
                        continue
                    rows, before, ref, stats, decode = prepare(book, panel)
                    gold.extend(rows)
                    outputs["before"].extend(before)
                    outputs["ichkil"].extend(ref)
                    outputs["after"].extend(decode(weights, True))
                    outputs["training"].extend(decode([w if i%4 < 2 else 0. for i, w in enumerate(weights)]))
                    result["works"][book] = stats
                result[group] = {k: compare_reports(gold, outputs[k], outputs["after"])
                                 for k in ("before", "ichkil", "training")}
            return result

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {(name, key): pool.submit(run, name, key == "local")
                for name in ("independent", "adapted") for key in ("fixed", "local")}
        for (name, key), job in jobs.items():
            info["models"].setdefault(name, {})[key] = job.result()
    (out/"votes.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    study(*map(Path, sys.argv[1:]))
