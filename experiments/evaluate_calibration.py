"""Fit three-reader calibration profiles on disjoint samples and replay the decoded text."""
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
from evaluate_endings import decoder
from evaluate_expanded import replay
from evaluate_joint_letters import exact
from evaluate_joint_profiles import edited_reference, read_panel, take
from standalone import inputs
from test_edition import LETTER, apply, digits, pointed
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

KINDS = ("scales", "full", "choice")


def triples(panel, name):
    arrays = panel[3]
    return np.stack([arrays[k] for k in (name, "gru", "network")], axis=1).astype("<f4")


def features(rows):
    for _, row in rows:
        for word, _ in row:
            letters = [0]+[LETTER[c] for c in word]+[0]
            for a, b, c in zip(letters, letters[1:], letters[2:]):
                yield [int(a == 0)+2*int(c == 0), 4+a, 44+b, 84+c]


def reference(profile, data, rows):
    header, params, *rest = profile.read_text().splitlines()
    magic, layout, raw, size = header.split()
    if magic not in ("crisp-stack-1", "crisp-stack-choice-1") or int(size) != 1872:
        raise ValueError("unexpected calibration profile")
    weights = np.array(params.split(), dtype=np.float64).reshape(2, 2, 3)
    bias = np.array([s.split() for s in rest[:124]], dtype=np.float64)
    keys = np.asarray(list(features(rows)))
    groups = weights[(keys[:, 3] == 84).astype(int)]
    rel = np.clip(data-data[:, :, 1:].max(2, keepdims=True), -16., 16.)
    y = bias[keys].sum(1)
    y[:, 0] += (groups[:, 0]*rel[:, :, 0]).sum(1)
    y[:, 1:] += (groups[:, 1, :, None]*rel[:, :, 1:]).sum(1)
    if magic == "crisp-stack-choice-1":
        extra = np.array(rest.pop(124).split(), dtype=np.float64).reshape(2, 2, 3)
        prior = extra[(keys[:, 3] == 84).astype(int)]
        margin = (prior[:, 0]*rel[:, :, 0]).sum(1).astype("<f4")
        peak = (prior[:, 1, :, None]*rel[:, :, 1:]).sum(1).astype("<f4").max(1)
        y = y.astype("<f4")
        y[:, 0] = margin-peak
        y[:, 1:] -= y[:, 1:].max(1, keepdims=True)
    edits = dict(line.split() for line in rest[125:])
    if rest[124] != f"crisp-edition-1 0 {len(edits)}" or not np.isfinite(y).all():
        raise ValueError("invalid calibration output")
    return y.astype("<f4"), bool(int(raw)), edits, weights, int(layout)


def read_scores(source, cache, metadata, manifest):
    panels = {}
    for key in PANELS:
        panel = read_panel(source, metadata["panels"][key], key)
        for tag in ("gru", "context"):
            path = cache/(key+"-"+tag)
            verify(path, manifest["panels"][key][tag])
            array = np.fromfile(path, dtype="<f4").reshape(-1, 15)
            if len(array) != panel[2][-1] or not np.isfinite(array).all():
                raise ValueError("invalid cache")
            panel[3]["network" if tag == "context" else tag] = array
        panel[3]["pair"] = (panel[3]["independent"]+panel[3]["gru"])*.5
        panels[key] = panel
    return panels


def evaluate(runtime, executable, source, cache, sequence, gru, independent, adapted, prior, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import words
    binary = str(executable.resolve())
    out.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    verify(sequence/"combined.bin", manifest["context"])
    verify(gru/"gru-q8_0.gguf", manifest["model"])
    old = json.loads((prior/"gru-eval.json").read_text())
    endings = json.loads((prior/"endings.json").read_text())["models"]["adapted"]
    info = dict(cache=digest(cache/"pair-cache.json"), previous=digest(prior/"gru-eval.json"),
                endings=digest(prior/"endings.json"), models={})
    panels = read_scores(source, cache, metadata, manifest)

    def request(args, text):
        return subprocess.check_output([binary, *args], input=text, text=True)

    def trial(name, folder, book, sample, test, fixed):
        ranker = [folder/"full.bin"] if name == "adapted" else []
        args = [sequence/"combined.bin", *ranker, folder/"model.gguf", gru/"gru-q8_0.gguf"]
        key = "adapted" if ranker else "pair"
        prior_profile = (endings["profile"] if fixed else endings["works"][book]) if ranker else (
            old["pair_profile"] if fixed else old["pair_works"][book])

        def earlier(panel):
            predict = decoder(binary, ranker, key, panel)
            if ranker:
                return predict(prior_profile["inner"], prior_profile["final"], prior_profile["raw"])
            return predict(prior_profile["strengths"], prior_profile["strengths"], prior_profile["raw"])

        outputs = dict(earlier=earlier(test))
        if fixed:
            outputs["ichkil"] = [s.split("\t")[0] for s in test[1]]
        else:
            outputs["ichkil"], _ = edited_reference(sample[0], sample[1], test[1])
            base, summary = edited_reference(sample[0], [x+"\t"+x for x in earlier(sample)],
                                              [x+"\t"+x for x in outputs["earlier"]])
            if summary["edits"] != prior_profile["edits"]:
                raise ValueError("prior edits differ")
            outputs["earlier"] = base
        stats = dict(labeled=sum(eligible(row) for _, row in sample[0]), reports=len(sample[0]))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            train, data = triples(sample, name), triples(test, name)
            train.tofile(root/"train")
            data.tofile(root/"test")
            gold = unicodedata.normalize("NFC", pointed(sample[0]))
            for kind in KINDS:
                fit = "fit-stack"+("" if kind == "full" else "-"+kind)
                profile = root/kind
                encoded = request([fit+"-cache", *ranker, root/"train"], gold)
                if fixed:
                    encoded = encoded.split("crisp-edition-1")[0]+"crisp-edition-1 0 0\n"
                profile.write_text(encoded)
                logits, raw, edits, weights, layout = reference(profile, data, test[0])
                if layout != int(bool(ranker)):
                    raise ValueError("wrong layout")
                if kind == "scales":
                    placement = logits.argmax(1) == 0
                elif kind == "choice" and not np.array_equal(placement, logits.argmax(1) == 0):
                    raise ValueError("choice calibration changed raw placement")
                original = replay(binary, logits, test[0], ranker, dict(raw=raw))
                lines = request(["stack-replay", profile, *ranker, root/"test"], inputs(test[0])).splitlines()
                for before, after in zip(original, lines, strict=True):
                    for (word, pred), (actual, got) in zip(words(before), words(after), strict=True):
                        if word != actual or digits(got) != apply(word, pred, edits):
                            raise ValueError("independent score replay differs")
                # Exercise the GGUF path on every work, keeping the complete replay above.
                probe = inputs(test[0][:1])
                if request(["--stack", profile, *args], probe).splitlines() != lines[:1]:
                    raise ValueError("live reader differs")
                if fixed and book == PANELS[1]:
                    small = take(sample, 0, 2)
                    triples(small, name).tofile(root/"probe")
                    labels = unicodedata.normalize("NFC", pointed(small[0]))
                    if request([fit, *args], labels) != request([fit+"-cache", *ranker, root/"probe"], labels):
                        raise ValueError("live fit differs")
                settings = dict(sha256=digest(profile), bytes=profile.stat().st_size, raw=raw, edits=len(edits),
                                weights=weights.tolist())
                if fixed:
                    train_scores = reference(profile, train, sample[0])[0]
                    votes = [exact(sample[0], replay(binary, train_scores, sample[0], ranker, dict(raw=mode)))
                             for mode in (False, True)]
                    if raw != (votes[1] > votes[0]):
                        raise ValueError("wrong spelling selection")
                    settings["votes"] = votes
                    if book == PANELS[1]:
                        (out/(name+"-"+kind+".profile")).write_text(encoded)
                stats[kind] = settings
                outputs[kind] = lines
        return stats, test[0], outputs

    def collect(jobs, fixed):
        profiles, rows, lines = {}, [], defaultdict(list)
        for tag, job in jobs.items():
            settings, test, predictions = job.result()
            profiles[tag] = settings
            rows.extend(test)
            for key, values in predictions.items():
                lines[key].extend(values)
        if fixed and any(p != profiles[PANELS[1]] for p in profiles.values()):
            raise ValueError("shared calibration changed")
        comparisons = {a+"_to_"+b: compare_reports(rows, lines[a], lines[b])
                       for a, b in (("earlier", "scales"), ("earlier", "full"), ("scales", "full"),
                                    ("ichkil", "scales"), ("ichkil", "full"), ("earlier", "choice"),
                                    ("ichkil", "choice"), ("scales", "choice"), ("full", "choice"))}
        return profiles[PANELS[1]] if fixed else profiles, comparisons

    with ThreadPoolExecutor(max_workers=3) as pool:
        for name, folder in (("independent", independent), ("adapted", adapted)):
            verify(folder/"model.gguf", metadata[name]["model"])
            if name == "adapted":
                verify(folder/"full.bin", metadata[name]["table"])
            fixed, local = {}, {}
            for key in PANELS[1:]:
                panel = panels[key]
                fixed[key] = pool.submit(trial, name, folder, key, panels["calibration"], panel, True)
                grouped = defaultdict(list)
                for i, (book, _) in enumerate(panel[0]):
                    grouped[book].append(i)
                for book, ids in grouped.items():
                    if book in local or ids != list(range(ids[0], ids[-1]+1)):
                        raise ValueError("invalid work partitions")
                    cut = ids[0]+len(ids)//5
                    local[book] = pool.submit(trial, name, folder, book, take(panel, ids[0], cut),
                                              take(panel, cut, ids[-1]+1), False)
            shared, a = collect(fixed, True)
            works, b = collect(local, False)
            info["models"][name] = dict(profile=shared, works=works, fixed=a, local=b)
            print(name, a["earlier_to_full"]["total"]["paired"], b["earlier_to_full"]["total"]["paired"], flush=True)
    (out/"calibration.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
