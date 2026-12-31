"""Measure sensitivity to three calibration samples on a common untouched suffix per work."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores, triples
from evaluate_joint_profiles import edited_reference, take
from standalone import inputs
from test_edition import pointed
from test_mixed import compare_reports, verify
from train_beam_context import digest
from transfer_data import eligible

SAMPLES = ("first", "second", "third", "pooled")


def run(runtime, executable, source, cache, adapted, out, votes=None, support=None):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(executable.resolve())
    metadata = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    verify(source/"joint-cache.json", manifest["cache"])
    verify(adapted/"full.bin", metadata["adapted"]["table"])
    panels = read_scores(source, cache, metadata, manifest)
    info = dict(cache=digest(cache/"pair-cache.json"), works={}, samples={})
    out.mkdir(exist_ok=True, parents=True)
    if votes:
        settings = json.loads((votes/"votes.json").read_text())
        verify(votes/"table.json", settings["table"])
        verify(support, json.loads((votes/"table.json").read_text())["sha256"])
        info.update(votes=digest(votes/"votes.json"), changes={})

    def test(book, sample, suffix):
        summary = dict(reports=len(sample[0]), labeled=sum(eligible(row) for _, row in sample[0]))
        lines = {}
        lines["ichkil"], _ = edited_reference(sample[0], sample[1], suffix[1])
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            train, test, profile = (folder/f for f in ("train", "test", "profile"))
            if votes:
                counts = folder/"counts"
                counts.write_bytes(subprocess.check_output([binary, "support-scores", support],
                                                            input=inputs(suffix[0]).encode()))
            for name in ("independent", "adapted"):
                args = [adapted/"full.bin"] if name == "adapted" else []
                triples(sample, name).tofile(train)
                triples(suffix, name).tofile(test)
                profile.write_bytes(subprocess.check_output([binary, "fit-stack-cache", *args, train],
                                    input=unicodedata.normalize("NFC", pointed(sample[0])).encode()))
                summary[name] = digest(profile)
                lines[name] = subprocess.check_output([binary, "stack-replay", profile, *args, test],
                                                      input=inputs(suffix[0]), text=True).splitlines()
                if votes:
                    weights = settings["models"][name]["local"]["weights"]
                    config = folder/"config"
                    config.write_text("crisp-votes-1 "+" ".join(map(str, weights))+"\n"+
                                      unicodedata.normalize("NFC", pointed(sample[0])))
                    lines[name+"_votes"] = subprocess.check_output(
                        [binary, "vote-replay", config, counts, profile, *args, test],
                        input=inputs(suffix[0]), text=True).splitlines()
        return book, summary, suffix[0], lines

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = defaultdict(list)
        for key in PANELS[1:]:
            panel = panels[key]
            groups = defaultdict(list)
            for i, (book, _) in enumerate(panel[0]):
                groups[book].append(i)
            for book, ids in groups.items():
                n = len(ids)//5
                if not n or book in info["works"] or ids != list(range(ids[0], ids[-1]+1)):
                    raise ValueError("invalid report partition")
                start, stop = ids[0], ids[-1]+1
                suffix = take(panel, start+3*n, stop)
                info["works"][book] = dict(reports=len(ids), scored=len(suffix[0]),
                                           words=sum(eligible(row) for _, row in suffix[0]), samples={})
                for k, label in enumerate(SAMPLES):
                    a, b = (k, k+1) if k < 3 else (0, 3)
                    sample = take(panel, start+a*n, start+b*n)
                    jobs[label].append(pool.submit(test, book, sample, suffix))
        for label in SAMPLES:
            rows, lines = [], defaultdict(list)
            for job in jobs[label]:
                book, summary, held, output = job.result()
                info["works"][book]["samples"][label] = summary
                rows.extend(held)
                for name, result in output.items():
                    lines[name].extend(result)
            info["samples"][label] = {name: compare_reports(rows, lines["ichkil"], lines[name])
                                      for name in ("independent", "adapted")}
            if votes:
                info["changes"][label] = {
                    name: {key: compare_reports(rows, lines[key], lines[name+"_votes"])
                           for key in ("ichkil", name)}
                    for name in ("independent", "adapted")}
            print(label, len(rows), flush=True)
    if votes:
        old = json.loads((votes/"samples.json").read_text())
        if any(info.pop(k) != old[k] for k in ("cache", "works", "samples")):
            raise ValueError("calibration sample baselines differ")
        info["prior"] = digest(votes/"samples.json")
    (out/("vote-samples.json" if votes else "samples.json")).write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
