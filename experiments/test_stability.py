"""Enumerate report subsets for two editions and verify the leave-one-report-out decision."""
from collections import defaultdict
from itertools import chain
import json
from math import comb
from pathlib import Path
import subprocess
import sys

import numpy as np

from cache_placement import fingerprints
from paired_arabic import panel
from test_edition import digits, replay, pointed
from standalone import inputs


def entries(row, predicted):
    for (w, ref), (a, b) in zip(row, predicted, strict=True):
        if min(ref) >= 0 and max(ref):
            yield w, digits(a), digits(b), digits(ref)


def encode(items):
    return str(len(items))+"\n"+"".join(" ".join(record)+"\n" for record in items)


def summarize(trials, baseline):
    result = {"samples": len(trials)}
    for index, name in enumerate(("ordinary", "stable")):
        values = [trial[index+2] for trial in trials]
        result[name] = dict(placed=sum(trial[index] for trial in trials), worse=sum(v < baseline for v in values),
                            exact_sum=sum(values), minimum=min(values), maximum=max(values))
    return result


def main():
    runtime, directory, scores, target = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import keys, words
    root = Path(directory)
    cache = np.load(scores, allow_pickle=False)
    if any(cache[k] != v for k, v in fingerprints(root).items()):
        raise ValueError("compact weights changed")
    work = Path("arabic-cache")
    work.mkdir(exist_ok=True)
    initial, reserve = [[(b, r) for b, _, _, r in panel(work, flag)] for flag in (False, True)]
    protected = set().union(*(keys(row) for _, row in reserve))
    before = replay(initial, cache, "initial", root/"placement.txt")
    after = replay(reserve, cache, "reserve", root/"placement.txt")
    output = {}
    for author in sorted({book.split("/")[0] for book, _ in initial}):
        prefix = author+"/"
        fit = [i for i, (book, row) in enumerate(initial) if book.startswith(prefix) and not keys(row) & protected]
        test = [i for i, (book, _) in enumerate(reserve) if book.startswith(prefix)]
        disjoint = len(fit)
        fit = [i for i in fit if any(min(g) >= 0 and max(g) for _, g in initial[i][1])]
        samples = [list(entries(initial[i][1], before[i])) for i in fit]
        print(author, disjoint, [len(row) for row in samples], flush=True)
        deltas = [sum(int(g == b)-int(g == a) for _, a, b, g in report) for report in samples]
        held = list(chain.from_iterable(entries(reserve[i][1], after[i]) for i in test))
        baseline = sum(g == a for _, a, b, g in held)
        payload = str(len(fit))+"\n"+"".join(map(encode, samples))+encode(held)
        raw = subprocess.check_output(["./test-stability"], input=payload, text=True)
        results = defaultdict(list)
        by_mask = {}
        for line in raw.splitlines():
            mask, original, stable, plain, guarded = map(int, line.split())
            subset = [v for i, v in enumerate(deltas) if mask & (1 << i)]
            net = sum(subset)
            if (mask in by_mask or original != int(net > 0) or
                    stable != int(net > 0 and all(net-d > 0 for d in subset))):
                raise ValueError("native selection differs")
            by_mask[mask] = (stable, guarded)
            results[len(subset)].append((original, stable, plain, guarded))
        n = len(fit)
        for k in (1, 3, 5, n):
            if len(results[k]) != comb(n, k):
                raise ValueError("incomplete subset enumeration")
        # Check the real shell path with and without a single influential report.
        for k in (1, n):
            sample = pointed([initial[i] for i in fit[:k]])
            wrapper = ["bash", "restore_arabic.sh"]
            profile = Path("stable.profile")
            profile.write_text(subprocess.check_output(wrapper+["fit-stable", root], input=sample, text=True))
            chosen, correct = by_mask[(1 << k)-1]
            if int(profile.read_text().split()[1]) != chosen:
                raise ValueError("wrong live profile")
            if k == n:
                text = inputs(reserve[i] for i in test)
                actual = subprocess.check_output(wrapper+["--edition", profile, root], input=text, text=True)
                matches = 0
                for i, line in zip(test, actual.splitlines(), strict=True):
                    for (word, ref), (w, y) in zip(reserve[i][1], words(line), strict=True):
                        if word != w:
                            raise ValueError("changed base word")
                        matches += min(ref) >= 0 and max(ref) > 0 and ref == y
                if correct != matches:
                    raise ValueError("native score differs")
        output[author] = dict(words=len(held), baseline=baseline, fit=n, unscored=disjoint-n,
                              subsets={k: summarize(results[k], baseline) for k in sorted(results)})
    Path(target).write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
