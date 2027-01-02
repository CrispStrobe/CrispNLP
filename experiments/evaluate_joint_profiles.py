"""Fit joint profiles in C++ and measure fixed and same-edition calibration separately."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import numpy as np

from cache_joint_panels import PANELS
from evaluate_joint_letters import combine, exact
from standalone import inputs, records
from test_edition import MARKS, apply, digits, pointed
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

GRID = (0., .125, .25, .5, 1., 2.)


def read_panel(cache, meta, panel):
    path = cache/(panel+".txt")
    verify(path, meta["labels"])
    rows = list(records(path))
    if hashlib.sha256(inputs(rows).encode()).hexdigest() != meta["input"]:
        raise ValueError("input mismatch")
    for key in ("network", "ichkil", "adapted", "independent"):
        verify(cache/(panel+"-"+key), meta[key])
    refs = (cache/(panel+"-ichkil")).read_text().splitlines()
    offsets = np.cumsum([0]+[sum(len(w) for w, _ in row) for _, row in rows])
    arrays = {}
    for key in ("network", "adapted", "independent"):
        scores = np.fromfile(cache/(panel+"-"+key), dtype="<f4").reshape(-1, 15)
        if len(scores) != offsets[-1] or not np.isfinite(scores).all():
            raise ValueError("invalid score cache")
        arrays[key] = scores
    return rows, refs, offsets, arrays


def edited_reference(calibration, refs, test_refs):
    """Give original Ichkil the same pointed examples and repeated-edit thresholds."""
    from arabic import words
    pairs = [line.split("\t") for line in refs]
    columns = list(zip(*pairs, strict=True))
    scores = [exact(calibration, lines) for lines in columns]
    # Match the native fitter's preference for reader spelling on a tie.
    selected = int(scores[1] >= scores[0])
    counts = defaultdict(Counter)
    for (_, row), prediction in zip(calibration, columns[selected], strict=True):
        for (word, gold), (w, tags) in zip(row, words(prediction), strict=True):
            if word != w:
                raise ValueError("unexpected word alignment")
            if min(gold) < 0 or not max(gold):
                continue
            src, dst = digits(tags), digits(gold)
            counts["W"+word+":"+src][dst] += 1
            if len(src) > 1:
                counts["I"+word+":"+src[:-1]][dst[:-1]] += 1
            padded = "^"+word+"$"
            for j, mark in enumerate(src):
                counts["L"+padded[j:j+3]+":"+mark][dst[j]] += 1
    edits = {}
    for key, votes in counts.items():
        minimum, tenths = (4, 9) if key.startswith("L") else (2, 8)
        best, value = votes.most_common(1)[0]
        if value >= minimum and 10*value >= tenths*sum(votes.values()) and key.split(":")[1] != best:
            edits[key] = best
    lines = []
    for line in test_refs:
        tokens = []
        for word, tags in words(line.split("\t")[selected]):
            corrected = apply(word, tags, edits)
            tokens.append("".join(c+MARKS[int(t, 16)] for c, t in zip(word, corrected, strict=True)))
        lines.append(" ".join(tokens))
    return lines, dict(raw=not selected, scores=scores, edits=len(edits))


def fit(binary, path, args, rows, auto, paired=False):
    sample = unicodedata.normalize("NFC", pointed(rows))
    command = "fit-joint-pair" if paired else ("fit-joint" if auto else "fit-joint-styled")
    profile = subprocess.check_output([binary, command, *args], input=sample, text=True)
    path.write_text(profile)
    first, second, *rules = profile.splitlines()
    magic, category, layout, p, c = first.split()
    pair = float(p), float(c)
    if magic not in ("crisp-joint-1", "crisp-joint-raw-1") or (
            category, layout) != ("t", "3" if paired else ("2" if len(args) == 3 else "0")):
        raise ValueError("wrong profile layout")
    if second != f"crisp-edition-1 0 {len(rules)}" or not all(v in GRID for v in pair):
        raise ValueError("invalid calibration")
    return pair, dict(line.split() for line in rules), magic == "crisp-joint-raw-1"


def measure(binary, directory, network, name, profiles, subset, calibration, report_path, auto, second=None):
    from arabic import words
    ranker = [directory/"full.bin"] if name == "adapted" else []
    args = [network, *ranker, directory/"model.gguf"]
    if second is not None:
        assert not ranker and auto
        args.append(second)
    rows, raw_refs, offsets, arrays = subset
    base, aux = arrays[name], arrays["network"]
    labels = sum(eligible(row) for _, row in calibration)
    pair, edits, raw_mode = fit(binary, report_path, args, calibration, auto, second is not None)
    text = inputs(rows)

    def decode(*params):
        return subprocess.check_output([binary, *params], input=text, text=True).splitlines()

    with tempfile.TemporaryDirectory() as work:
        scores = Path(work)/"scores"

        def replay(pair, raw=False):
            combine(base, aux, *pair).tofile(scores)
            return decode("beam-replay-raw" if raw else "beam-replay", *ranker, scores)

        baseline = replay((0., 0.))
        mixed = replay(pair, raw_mode)
        actual = decode("--joint-pair" if second is not None else "--joint-profile", report_path, *args)
        for before, after in zip(mixed, actual, strict=True):
            for (w, tags), (v, got) in zip(words(before), words(after), strict=True):
                if v != w or digits(got) != apply(w, tags, edits):
                    raise ValueError("calibrated native output differs from replay")
        info = dict(reports=len(calibration), labeled=labels, strengths=pair, edits=len(edits),
                    bytes=report_path.stat().st_size, sha256=digest(report_path))
        if auto:
            info["raw"] = raw_mode
        if profiles is None:
            # Independently enumerate the grid for the shared calibration sample.
            pairs = [(p, c) for p in GRID for c in GRID]
            cases = [(weights, raw) for raw in ([False, True] if auto else [False]) for weights in pairs]
            votes = [exact(rows, replay(weights, raw)) for weights, raw in cases]
            if cases[votes.index(max(votes))] != (pair, raw_mode):
                raise ValueError("native selection differs")
            info["votes"] = votes
            return info
        prior = replay(profiles["strengths"], profiles.get("raw", False))
    raw, styled = zip(*(line.split("\t") for line in raw_refs), strict=True)
    return info, dict(raw=raw, ichkil=styled, base=baseline, fixed=prior, weights=mixed, edited=actual)


def take(panel, start, stop):
    rows, refs, offsets, arrays = panel
    a, b = offsets[start], offsets[stop]
    return (rows[start:stop], refs[start:stop], offsets[start:stop+1]-a,
            {k: v[a:b] for k, v in arrays.items()})


def frozen(binary, folder, name, net, profile, panel):
    # No target sample. Include the first fifth as well as the local test suffix.
    rows, refs, _, arrays = panel
    raw, styled = zip(*(line.split("\t") for line in refs), strict=True)
    table = [folder/"full.bin"] if name == "adapted" else []
    text = inputs(rows)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"scores"

        def replay(pair, raw_mode=False):
            combine(arrays[name], arrays["network"], *pair).tofile(path)
            mode = "beam-replay-raw" if raw_mode else "beam-replay"
            return subprocess.check_output([binary, mode, *table, path], input=text, text=True).splitlines()

        baseline = replay((0., 0.))
        mixed = replay(profile["strengths"], profile.get("raw", False))
        # Install the selected strengths without transferring any lexical edits.
        settings = Path(work)/"weights"
        p, c = profile["strengths"]
        header = "crisp-joint-raw-1" if profile.get("raw") else "crisp-joint-1"
        settings.write_text(f"{header} t {2 if table else 0} {p} {c}\ncrisp-edition-1 0 0\n")
        predicted = subprocess.check_output([binary, "--joint-profile", settings, net, *table, folder/"model.gguf"],
                                            input=text, text=True).splitlines()
        if mixed != predicted:
            raise ValueError("fixed native output differs from replay")
    return {k: compare_reports(rows, lines, predicted)
            for k, lines in (("base", baseline), ("raw", raw), ("ichkil", styled))}


def run(runtime, executable, cache, source, independent, adapted, out, auto):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import keys
    binary = str(executable.resolve())
    meta = json.loads((cache/"joint-cache.json").read_text())
    net = source/"tashkeela.bin"
    verify(net, meta["joint"])
    panels = {k: read_panel(cache, meta["panels"][k], k) for k in PANELS}
    info = dict(cache=digest(cache/"joint-cache.json"), grid=GRID, reports={}, models={})
    jobs, controls = [], {}
    seen = set()
    for panel, batch in panels.items():
        rows = batch[0]
        groups = defaultdict(list)
        for i, (book, row) in enumerate(rows):
            seq = keys(row)
            if seq & seen:
                raise ValueError("panels overlap")
            seen.update(seq)
            groups[book].append(i)
        if panel == "calibration":
            continue
        for book, ids in groups.items():
            if ids != list(range(ids[0], ids[-1]+1)) or len(ids) < 5:
                raise ValueError("invalid report groups")
            cut = ids[0]+len(ids)//5
            sample = rows[ids[0]:cut]
            test = take(batch, cut, ids[-1]+1)
            info["reports"][book] = dict(panel=panel, fit=len(sample), test=len(test[0]),
                                        labeled=sum(eligible(row) for _, row in sample),
                                        scored=sum(eligible(row) for _, row in test[0]))
            if auto:
                controls[book], info["reports"][book]["reference"] = edited_reference(
                    sample, batch[1][ids[0]:cut], test[1])
            jobs.append((panel, book, sample, test))

    out.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool, tempfile.TemporaryDirectory() as tmp:
        fits = {}
        for name, folder in (("independent", independent), ("adapted", adapted)):
            verify(folder/"model.gguf", meta[name]["model"])
            verify(folder/"full.bin", meta[name]["table"])
            fixed = pool.submit(measure, binary, folder, net, name, None, panels["calibration"],
                                panels["calibration"][0], out/(name+".profile"), auto)
            fits[name] = (folder, fixed)
        for name, (folder, fit_job) in fits.items():
            pooled = fit_job.result()
            print(name, pooled, flush=True)
            model = info["models"][name] = dict(fixed=pooled, local={}, panels={})
            pending = [(p, book, test, pool.submit(measure, binary, folder, net, name, pooled, test, sample,
                                                   Path(tmp)/(name+book), auto))
                       for p, book, sample, test in jobs]
            checks = {p: pool.submit(frozen, binary, folder, name, net, pooled, panels[p]) for p in PANELS[1:]}
            for panel in PANELS[1:]:
                reports, lines = [], defaultdict(list)
                for p, book, test, job in pending:
                    if p != panel:
                        continue
                    local, output = job.result()
                    model["local"][book] = local
                    if auto:
                        lines["reference"].extend(controls[book])
                    reports.extend(test[0])
                    for k, vals in output.items():
                        lines[k].extend(vals)
                pairs = [("base", "fixed"), ("ichkil", "fixed"), ("raw", "fixed"),
                         ("fixed", "weights"), ("weights", "edited"), ("fixed", "edited"),
                         ("ichkil", "edited")]
                if auto:
                    pairs.extend([("raw", "edited"), ("reference", "edited")])
                model["panels"][panel] = {a+"_to_"+b: compare_reports(reports, lines[a], lines[b])
                                          for a, b in pairs}
            model["frozen"] = {p: task.result() for p, task in checks.items()}
    (out/("joint-auto.json" if auto else "joint-profiles.json")).write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    auto = sys.argv[1:2] == ["--auto"]
    run(*map(Path, sys.argv[2 if auto else 1:]), auto=auto)
