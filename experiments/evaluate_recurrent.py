"""Measure compact Arabic Q8 models and refit the optional word correction on development only."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from standalone import fit, inputs, records, score_outputs

PANELS = ("initial", "fresh", "reserve")


def paired(rows, baseline, trial):
    # The two compact models share the normalized input but have different base predictions.
    lines = "".join(a+"\t"+b+"\n" for a, b in zip(baseline, trial, strict=True))
    results = score_outputs(rows, lines)
    for record in [*results["works"].values(), results["total"]]:
        record["previous"] = record.pop("pilot")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path, help="screened reports and Q8 exports")
    parser.add_argument("previous", type=Path, help="existing word context bundle")
    parser.add_argument("output", type=Path, help="new directory for the selected bundle")
    parser.add_argument("binary")
    args = parser.parse_args()
    data, old, target = args.data, args.previous, args.output
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from devotional import EXPECTED
    from arabic import words
    torch.set_num_threads(2)
    if (data/"sources.json").read_bytes() != (old/"sources.json").read_bytes():
        raise ValueError("screened corpus changed")

    paths = {"pilot": old/"pilot.gguf", "scratch": data/"standalone-q8_0.gguf",
             "adapted": data/"adapted.gguf"}
    metadata = {"pilot": {"sha256": EXPECTED["pilot"]},
                "scratch": json.loads((data/"neural.json").read_text()),
                "adapted": json.loads((data/"adapted.json").read_text())}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[name]["sha256"]:
            raise ValueError(f"{name} digest mismatch")
    prior = json.loads((old/"words-context.json").read_text())
    if hashlib.sha256((old/"words.bin").read_bytes()).hexdigest() != prior["word_sha256"]:
        raise ValueError("word encoder changed")
    target.mkdir()
    dev = list(records(data/"dev.txt"))

    def run(rows, *params):
        return subprocess.check_output([args.binary, *params], input=inputs(rows), text=True).splitlines()

    def compact(rows):
        return {k: run(rows, "--base", path) for k, path in paths.items()}

    # Select by *native*, unpadded Q8 predictions, before looking at any panel.
    predicted = compact(dev)
    development = {k: paired(dev, predicted["pilot"], v)["total"]["standalone"]
                   for k, v in predicted.items()}
    selected = max(development, key=lambda k: development[k]["exact"])
    print("Selected", selected, development, flush=True)
    for name in ("sources.json", "readings.txt", "patterns.bin", "network.bin",
                 "words.bin", "word-training.json"):
        shutil.copyfile(old/name, target/name)
    shutil.copyfile(paths[selected], target/"pilot.gguf")
    extra = [target/name for name in ("patterns.bin", "network.bin", "words.bin")]
    cmd = [args.binary, target/"pilot.gguf", target/"readings.txt"]
    weights = fit(cmd, dev, extra)
    params = target/"words-weights.txt"
    params.write_text("".join(" ".join(map(str, w))+"\n" for w in weights))
    metrics = dict(selected=selected, development=development, fit_reports=len(dev),
                   sha256=metadata[selected]["sha256"], word_sha256=prior["word_sha256"], weights=weights)
    raw = {"scratch": {}, "adapted": {}}
    corrected = {}
    revision = {"compact": {}, "words": {}, "ranked": {}}
    old_rank = json.loads((old/"rank.json").read_text())
    for panel in PANELS:
        rows = list(records(data/(panel+".txt")))
        predicted = compact(rows)
        for key in raw:
            raw[key][panel] = paired(rows, predicted["pilot"], predicted[key])
        before = run(rows, old/"pilot.gguf", old/"readings.txt", old/"words-weights.txt",
                     old/"patterns.bin", old/"network.bin", old/"words.bin")
        after = run(rows, *cmd[1:], params, *extra)
        for lines, key in ((before, "pilot"), (after, selected)):
            if [line.split("\t")[0] for line in lines] != predicted[key]:
                raise ValueError("compact and combined decoder disagree on base")
        corrected[panel] = paired(rows, [line.split("\t")[1] for line in before],
                                  [line.split("\t")[1] for line in after])
        metrics[panel] = score_outputs(rows, "\n".join(after))
        for book, work in corrected[panel]["works"].items():
            if work["previous"] != prior[panel]["works"][book]["standalone"]:
                raise ValueError(f"{panel} {book} previous word model changed")

        ranked = run(rows, "--rank", old/"rank.txt", old/"pilot.gguf", old/"readings.txt",
                     old/"words-weights.txt", old/"patterns.bin", old/"network.bin", old/"words.bin")
        first = {"compact": predicted["pilot"], "words": [line.split("\t")[1] for line in before],
                 "ranked": [line.split("\t")[1] for line in ranked]}
        for kind, original in first.items():
            revised = subprocess.check_output([args.binary, "--revise", paths["scratch"]],
                                              input="\n".join(original)+"\n", text=True).splitlines()
            for a, b, result in zip(original, predicted["scratch"], revised, strict=True):
                for (u, x), (v, y), (w, z) in zip(words(a), words(b), words(result), strict=True):
                    expected = [n if m and n else m for m, n in zip(x, y, strict=True)]
                    if u != v or v != w or z != expected:
                        raise ValueError("native revision changed an unexpected position")
            revision[kind][panel] = paired(rows, original, revised)
        for book, work in revision["ranked"][panel]["works"].items():
            if work["previous"] != old_rank[panel]["works"][book]["standalone"]:
                raise ValueError(f"{panel} {book} previous ranker changed")

    for name, result in (("revision", revision), ("compact", raw), ("replacement", corrected), ("words-context", metrics)):
        (target/(name+".json")).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
