"""Measure separate final-letter calibration on the frozen word-context comparison."""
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
from evaluate_expanded import replay
from evaluate_joint_letters import combine, exact
from evaluate_joint_profiles import GRID, edited_reference, measure, read_panel, take
from standalone import inputs
from test_edition import apply, digits, pointed
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

ENDINGS = GRID+(3., 4.)


def split_fit(binary, args, sample, path):
    text = unicodedata.normalize("NFC", pointed(sample))
    profile = subprocess.check_output([binary, "fit-joint-split", *args], input=text, text=True)
    path.write_text(profile)
    first, second, *rules = profile.splitlines()
    magic, source, layout, p, c, pe, ce = first.split()
    if magic not in ("crisp-joint-split-1", "crisp-joint-split-raw-1") or (
            source, layout) != ("t", "2" if len(args) == 3 else "0"):
        raise ValueError("unexpected split profile")
    inner, final = [float(p), float(c)], [float(pe), float(ce)]
    if (second != f"crisp-edition-1 0 {len(rules)}" or any(v not in GRID for v in inner)
            or any(v not in ENDINGS for v in final)):
        raise ValueError("invalid calibration")
    info = dict(reports=len(sample), labeled=sum(eligible(row) for _, row in sample),
                inner=inner, final=final, raw=magic == "crisp-joint-split-raw-1", edits=len(rules),
                bytes=path.stat().st_size, sha256=digest(path))
    return info, dict(line.split() for line in rules)


def decoder(binary, ranker, name, panel):
    rows, _, _, arrays = panel
    base, aux = arrays[name], arrays["network"]
    last = np.cumsum([len(w) for _, row in rows for w, _ in row])-1
    if last[-1]+1 != len(base):
        raise ValueError("ending alignment mismatch")

    def decode(inner, final, raw):
        logits = combine(base, aux, *inner)
        logits[last] = combine(base[last], aux[last], *final)
        return replay(binary, logits, rows, ranker, dict(raw=raw))
    return decode


def verify_search(panel, decode, before, split):
    """Independently replay the two searches. The existing weights win ties."""
    pair, raw = before["strengths"], before["raw"]
    count = max(before["votes"])
    if split["raw"] != raw or exact(panel[0], decode(pair, pair, raw)) != count:
        raise ValueError("frozen profile differs")
    final = pair
    split["ending_votes"] = []
    for p in ENDINGS:
        for c in ENDINGS:
            vote = exact(panel[0], decode(pair, [p, c], raw))
            split["ending_votes"].append(vote)
            if vote > count:
                count, final = vote, [p, c]
    inner = pair
    split["inner_votes"] = []
    for p in GRID:
        for c in GRID:
            vote = exact(panel[0], decode([p, c], final, raw))
            split["inner_votes"].append(vote)
            if vote > count:
                count, inner = vote, [p, c]
    if inner != split["inner"] or final != split["final"]:
        raise ValueError("native split differs from replay")


def evaluate(runtime, executable, cache, independent, adapted, source, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import words
    binary = str(executable.resolve())
    meta = json.loads((cache/"joint-cache.json").read_text())
    receipt = source/"sequence-eval.json"
    previous = json.loads(receipt.read_text())
    network = source/"combined.bin"
    verify(network, previous["networks"]["combined"]["sha256"])
    out.mkdir(exist_ok=True)
    panels = {key: read_panel(cache, meta["panels"][key], key) for key in PANELS}
    for rows, _, _, arrays in panels.values():
        native = subprocess.check_output([binary, "joint-scores", network], input=inputs(rows).encode())
        arrays["network"] = np.frombuffer(native, "<f4").reshape(-1, 15)
        if arrays["network"].shape != arrays["independent"].shape or not np.isfinite(arrays["network"]).all():
            raise ValueError("invalid joint scores")
    stats = dict(prior=digest(receipt), cache=digest(cache/"joint-cache.json"), grid=GRID,
                 endings=ENDINGS, models={})

    def test(name, folder, root, book, sample, test):
        before = previous["models"][name]
        fixed = before["profiles"]["combined"]
        ranker = [folder/"full.bin"] if name == "adapted" else []
        args = [network, *ranker, folder/"model.gguf"]
        info, edits = split_fit(binary, args, sample[0], root/"split")
        refit, lines = measure(binary, folder, network, name, fixed, test, sample[0], root/"old", True)
        refit["strengths"] = list(refit["strengths"])
        if refit != before["works"][book]["combined"] or refit["raw"] != info["raw"]:
            raise ValueError(f"{name} {book} pooled same-edition profile changed: {refit}")
        replayed = decoder(binary, ranker, name, test)(info["inner"], info["final"], info["raw"])
        actual = subprocess.check_output([binary, "--joint-profile", root/"split", *args],
                                         input=inputs(test[0]), text=True).splitlines()
        for a, b in zip(replayed, actual, strict=True):
            for (w, tags), (v, got) in zip(words(a), words(b), strict=True):
                if v != w or digits(got) != apply(w, tags, edits):
                    raise ValueError("split output differs from replay")
        reference, _ = edited_reference(sample[0], sample[1], test[1])
        return info, test[0], dict(original=lines["edited"], split=actual, ichkil=reference)

    def shared(name, folder):
        before = previous["models"][name]
        if before["selected"] != "combined" or before["tested"] != "combined":
            raise ValueError("unexpected baseline")
        prior = before["profiles"]["combined"]
        ranker = [folder/"full.bin"] if name == "adapted" else []
        args = [network, *ranker, folder/"model.gguf"]
        cal = panels["calibration"]
        profile = out/(name+".profile")
        choice, _ = split_fit(binary, args, cal[0], profile)
        verify_search(cal, decoder(binary, ranker, name, cal), prior, choice)
        # Shared settings must never import sample-specific lexical edits.
        first = profile.read_text().splitlines()[0]
        profile.write_text(first+"\ncrisp-edition-1 0 0\n")
        choice["fixed_sha256"] = digest(profile)
        rows, lines = [], defaultdict(list)
        for key in PANELS[1:]:
            panel = panels[key]
            decode = decoder(binary, ranker, name, panel)
            rows.extend(panel[0])
            lines["original"].extend(decode(prior["strengths"], prior["strengths"], prior["raw"]))
            lines["ichkil"].extend(line.split("\t")[0] for line in panel[1])
            actual = subprocess.check_output([binary, "--joint-profile", profile, *args],
                                             input=inputs(panel[0]), text=True).splitlines()
            if actual != decode(choice["inner"], choice["final"], choice["raw"]):
                raise ValueError("fixed output differs from replay")
            lines["split"].extend(actual)
        return choice, comparisons(rows, lines)

    def comparisons(rows, outputs):
        return {key: compare_reports(rows, outputs[key], outputs["split"]) for key in ("original", "ichkil")}

    with ThreadPoolExecutor(max_workers=3) as pool, tempfile.TemporaryDirectory() as work:
        jobs = {}
        for name, folder in (("independent", independent), ("adapted", adapted)):
            verify(folder/"model.gguf", meta[name]["model"])
            verify(folder/"full.bin", meta[name]["table"])
            jobs[name] = (pool.submit(shared, name, folder), {})
            for panel in PANELS[1:]:
                data = panels[panel]
                groups = defaultdict(list)
                for i, (book, _) in enumerate(data[0]):
                    groups[book].append(i)
                for book, ids in groups.items():
                    if ids != list(range(ids[0], ids[-1]+1)):
                        raise ValueError("noncontiguous reports")
                    cut = ids[0]+len(ids)//5
                    subdir = Path(work)/(name+"-"+book)
                    subdir.mkdir()
                    jobs[name][1][book] = pool.submit(test, name, folder, subdir, book,
                                                      take(data, ids[0], cut), take(data, cut, ids[-1]+1))
        for name, (shared_job, local_jobs) in jobs.items():
            choice, fixed = shared_job.result()
            works, rows, lines = {}, [], defaultdict(list)
            for book, job in local_jobs.items():
                works[book], test_rows, outputs = job.result()
                rows.extend(test_rows)
                for k, values in outputs.items():
                    lines[k].extend(values)
            local = comparisons(rows, lines)
            stats["models"][name] = dict(profile=choice, works=works, fixed=fixed, local=local)
            print(name, choice["inner"], choice["final"], fixed["original"]["total"]["paired"],
                  local["original"]["total"]["paired"], flush=True)
    (out/"endings.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
