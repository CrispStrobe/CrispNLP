"""Measure word changes before and after applying the same spelling to both models."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from ichkil_model import DIGESTS, original
from standalone import inputs, records
from test_mixed import compare_reports, verify
from test_vowel_spelling import rules


def spelling(line):
    from arabic import LABELS, words
    result = []
    for word, tags in words(line):
        if len(word) >= 2 and word.endswith("ا") and tags[-2] in (5, 12) and not tags[-1]:
            tags[-2:] = [8 if tags[-2] == 12 else 0, 5]
        tags = rules(word, tags, tags)
        result.append("".join(c+LABELS[m] for c, m in zip(word, tags, strict=True)))
    return " ".join(result)


def check_cli(binary):
    # Include both combining orders. Preserve existing bare alif and shadda.
    samples = [("", ""), ("قَوْلٌ", "قَوْلٌ"), ("قَالُوا", "قَالُوا"),
               ("شَيْئًا", "شَيْئاً"), ("حَقًّا", "حَقّاً"), ("حَقًّا", "حَقّاً"),
               ("نُوْرًا", "نُوراً"), ("كِتَابا", "كِتَابا"), ("ا", "ا")]
    given = "".join(a+"\n" for a, _ in samples)
    expected = "".join(b+"\n" for _, b in samples)
    actual = subprocess.check_output([binary, "normalize-spelling"], input=given, text=True)
    if actual != expected:
        raise ValueError(f"normalization changed {actual!r}")
    for args in (["--reader-spelling"], ["normalize-spelling"]):
        out = subprocess.run([binary, *args], input="abc\n", capture_output=True, text=True)
        if not out.returncode:
            raise ValueError("invalid input accepted")


def run(binary, model, rows, cache):
    text = inputs(rows)
    if cache is None:
        raw = subprocess.check_output([binary, "compare-spelling", model], input=text, text=True)
    else:
        raw = cache.read_text()
    unstyled, styled = zip(*(line.split("\t") for line in raw.splitlines()), strict=True)
    if len(unstyled) != len(rows) or any(spelling(a) != b for a, b in zip(unstyled, styled, strict=True)):
        raise ValueError("independent spelling replay failed")
    return unstyled, styled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "binary", "target"):
        parser.add_argument(name)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--adapted", type=Path)
    model.add_argument("--student", type=Path, help="directory with student.json and attention-q8_0.gguf")
    parser.add_argument("--baseline-cache", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(args.runtime)/"tools/diacritics/train"))
    check_cli(args.binary)
    source = original(Path("."), "q8_0")
    result = dict(baseline=DIGESTS["q8_0"], panels={})
    folder = args.adapted or args.student
    if folder:
        metadata, filename = (("student.json", "attention-q8_0.gguf") if args.student else
                              ("adapted.json", "adapted-q8_0.gguf"))
        train = json.loads((folder/metadata).read_text())
        verify(Path(args.data)/"sources.json", train["sources"])
        candidate = folder/filename
        verify(candidate, train["q8_0"]["sha256"])
        result["candidate"] = train["q8_0"]["sha256"]
    for panel in ("initial", "reserve", "dev", "fresh"):
        rows = list(records(Path(args.data)/(panel+".txt")))
        cached = args.baseline_cache/(panel+".base") if args.baseline_cache else None
        before, styled = run(args.binary, source, rows, cached)
        comparisons = {"spelling": (before, styled)}
        if folder:
            new, final = run(args.binary, candidate, rows, None)
            comparisons = {"raw": (before, new), "matched": (styled, final), "overall": (before, final)}
        results = {}
        for variant, pair in comparisons.items():
            report = compare_reports(rows, *pair)
            results[variant] = report
            total = report["total"]
            print(panel, variant, total["previous"]["exact"], total["standalone"]["exact"],
                  total["paired"], report["reports"], flush=True)
        result["panels"][panel] = results
    Path(args.target).write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
