"""Measure standalone single-GGUF calibration with and without embedding adaptation."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from cache_joint_panels import PANELS
from evaluate_calibration import read_scores, reference
from evaluate_expanded import replay
from evaluate_joint_profiles import edited_reference, take
from evaluate_reading_votes import BOOK, by_work, labels, read_extra
from standalone import inputs
from test_edition import apply, digits
from test_mixed import compare_reports, verify
from train_beam_context import digest


def evaluate(runtime, executable, source, cache, extra, embedding, trained, previous, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import words
    binary = str(executable.resolve())
    wrapper = str(Path(__file__).with_name("restore_arabic.sh").resolve())
    meta = json.loads((source/"joint-cache.json").read_text())
    manifest = json.loads((cache/"pair-cache.json").read_text())
    prior = json.loads(previous.read_text())
    verify(embedding/"embeddings.json", prior["embeddings"])
    fits = json.loads((embedding/"embeddings.json").read_text())
    verify(source/"joint-cache.json", fits["cache"])
    verify(extra/"ilam.json", fits["extra"])
    verify(trained/"gru-q8_0.gguf", manifest["model"])
    verify(embedding/(BOOK+".gguf"), fits["editions"][BOOK]["model"])
    panels = read_scores(source, cache, meta, manifest)
    panels["extra"] = read_extra(extra, manifest, meta)
    test = {k: v for tag in (*PANELS[1:], "extra") for k, v in by_work(panels[tag])}
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(prior=digest(previous), cache=digest(cache/"pair-cache.json"), profiles={})

    def trial(book):
        panel = test[book]
        original = panel[3]["gru"]
        path = embedding/(book+"-"+book)
        verify(path, fits["editions"][book]["scores"][book])
        tuned = np.fromfile(path, "<f4").reshape(original.shape)
        cut = len(panel[0])//5
        sample = take(panel, 0, cut)
        held = take(panel, cut, len(panel[0]))
        offset = panel[2][cut]
        text, pointed = inputs(held[0]), labels(sample[0])
        outputs = dict(ichkil=edited_reference(sample[0], sample[1], held[1])[0],
                       base=replay(binary, original[offset:], held[0], [], dict(raw=False)),
                       tuned=replay(binary, tuned[offset:], held[0], [], dict(raw=False)))
        info = {}
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data, profile, plain = (folder/k for k in ("scores", "solo", "plain"))

            def command(args, text, reject=False):
                proc = subprocess.run(args, text=True, input=text, capture_output=True)
                if reject:
                    if proc.returncode <= 0:
                        raise ValueError("expected clean rejection")
                elif proc.returncode:
                    raise ValueError(proc.stderr)
                return proc.stdout

            for tag, values in (("original", original), ("frozen", tuned), ("refit", tuned)):
                if tag != "frozen":
                    values[:offset].tofile(data)
                    output = command([binary, "fit-solo-cache", data], pointed)
                    profile.write_text(output)
                    if not output.startswith("crisp-solo-1\n"):
                        raise ValueError("invalid single-reader profile")
                    plain.write_text(output.split("\n", 1)[1])
                    info[tag] = dict(sha256=digest(profile), bytes=profile.stat().st_size)
                y = values[offset:]
                y.tofile(data)
                lines = command([binary, "solo-replay", profile, data], text).splitlines()
                triplet = np.stack((y, y, np.zeros_like(y)), axis=1)
                logits, raw, edits, _, _ = reference(plain, triplet, held[0])
                prediction = replay(binary, logits, held[0], [], dict(raw=raw))
                for a, b in zip(prediction, lines, strict=True):
                    for (word, pred), (actual, got) in zip(words(a), words(b), strict=True):
                        if word != actual or digits(got) != apply(word, pred, edits):
                            raise ValueError("independent score or edit replay differs")
                if book == BOOK:
                    model = trained/"gru-q8_0.gguf" if tag == "original" else embedding/(book+".gguf")
                    if tag != "frozen" and command(["bash", wrapper, "fit-solo", model], pointed) != output:
                        raise ValueError("live profile differs")
                    result = command(["bash", wrapper, "--solo", profile, model], text)
                    if result.splitlines() != lines:
                        raise ValueError("live single-reader predictions differ")
                outputs[tag] = lines
            if book == BOOK:
                command([binary, "solo-replay", plain, data], text, True)
                command([binary, "stack-replay", profile, data], text, True)
                command([binary, "solo-replay", profile, data], text+"و\n", True)
                command([binary, "solo-replay", profile, data], text.splitlines()[0], True)
                data.write_bytes(np.full(15, np.nan, "<f4").tobytes())
                command([binary, "fit-solo-cache", data], "وَ", True)
        return book, info, held[0], outputs

    with ThreadPoolExecutor(max_workers=3) as pool:
        for group in ("eight", "extra"):
            gold, outputs = [], defaultdict(list)
            jobs = [pool.submit(trial, book) for book in test if (book == BOOK) == (group == "extra")]
            for job in jobs:
                book, info, rows, lines = job.result()
                stats["profiles"][book] = info
                gold.extend(rows)
                for key, value in lines.items():
                    outputs[key].extend(value)
            comparisons = stats[group] = {}
            for variant, controls in (("original", ("base", "ichkil")), ("frozen", ("original", "tuned", "ichkil")),
                                      ("refit", ("original", "tuned", "ichkil"))):
                comparisons[variant] = {k: compare_reports(gold, outputs[k], outputs[variant]) for k in controls}
                print(group, variant, comparisons[variant]["ichkil"]["total"]["standalone"]["exact"], flush=True)
    (out/"solo.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:]))
