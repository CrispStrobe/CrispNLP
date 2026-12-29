"""Can calibrated disagreements improve Ichkil on the fixed reader panel?"""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import torch

from paired_arabic import fetch, panel


def features(a, b, j, prior):
    ia, ca = a
    ib, cb = b
    def logit(p):
        return math.log(max(p, .0001) / max(1-p, .0001))
    end = int(j+1 == len(ia))
    sa, sb = logit(ca[j]), logit(cb[j])
    counts = prior[j] if prior else Counter()
    return [1, end, sa, sb, min(ca), min(cb), sa*end, sb*end,
            int(ia[j] == 0), int(ib[j] == 0), int(ia[j] >= 8), int(ib[j] >= 8),
            math.log1p(counts[ia[j]]), math.log1p(counts[ib[j]]),
            sum(x != y for x, y in zip(ia, ib)) / len(ia)]


def read(engine, text, row):
    from arabic import words
    marked, confidence = engine.read(text)
    scores = iter(c for _, c in confidence)
    values = []
    for (a, _), (b, labels) in zip(row, words(marked), strict=True):
        if a != b:
            raise ValueError("word alignment")
        values.append((labels, [next(scores) for _ in b]))
    if next(scores, None) is not None:
        raise ValueError("letter alignment")
    return values


def decide(groups, reports, engines, stats, frozen=None):
    from eval_arabic import compare
    lex = {}
    fit = []
    for role, rows in groups.values():
        for row in rows:
            if role == "train":
                for word, labels in row:
                    if min(labels) >= 0 and max(labels) > 0:
                        counts = lex.setdefault(word, [Counter() for _ in word])
                        for c, label in zip(counts, labels):
                            c[label] += 1
            if role == "dev":
                fit.append(row)
    x, y = [], []
    def paired(row):
        plain = " ".join(w for w, _ in row)
        a, b = [read(engine, plain, row) for engine in engines]
        return zip(row, a, b, strict=True)
    for row in fit:
        for (word, labels), a, b in paired(row):
            if min(labels) < 0 or max(labels) == 0:
                continue
            for j, target in enumerate(labels):
                if a[0][j] == b[0][j] or target not in (a[0][j], b[0][j]):
                    continue
                x.append(features(a, b, j, lex.get(word)))
                y.append(int(b[0][j] == target))
    x = torch.tensor(x, dtype=torch.float64)
    y = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=x.dtype)
    penalty = 5 * torch.eye(len(w), dtype=x.dtype)
    penalty[0, 0] = 0
    for _ in range(15):
        p = (x @ w).sigmoid()
        gradient = x.T @ (p-y) + penalty @ w
        hessian = (x.T * (p*(1-p))) @ x + penalty
        w -= torch.linalg.solve(hessian, gradient)
    weights = w.tolist()
    if frozen is not None and max(abs(a-b) for a, b in zip(weights, frozen["weights"], strict=True)) > 1e-8:
        raise ValueError("calibration changed")
    if frozen is not None:
        weights = frozen["weights"]
    stats.update(fit_reports=len(fit), decisions=len(x), weights=weights, works={})
    print("calibration", len(fit), len(x), flush=True)
    seen = set()
    for book, ref, plain, row in reports:
        if (book, ref) in seen:
            raise ValueError("duplicate report")
        seen.add((book, ref))
        result = stats["works"].setdefault(book, dict(ichkil=Counter(), pilot=Counter(), combined=Counter(),
                                                     corrected=0, lost=0, switched_letters=0))
        left, right, mixed = [], [], []
        for (word, labels), a, b in paired(row):
            chosen = a[0].copy()
            for j, (first, second) in enumerate(zip(a[0], b[0])):
                if first == second:
                    continue
                z = sum(u*v for u, v in zip(weights, features(a, b, j, lex.get(word)), strict=True))
                if z > 0:
                    chosen[j] = second
                    result["switched_letters"] += 1
            left.append((word, a[0]))
            right.append((word, b[0]))
            mixed.append((word, chosen))
            if min(labels) >= 0 and max(labels) > 0:
                result["corrected"] += chosen == labels and a[0] != labels
                result["lost"] += chosen != labels and a[0] == labels
        for items, name in [(left, "ichkil"), (right, "pilot"), (mixed, "combined")]:
            compare(row, items, result[name])
    stats["total"] = {name: sum((v[name] for v in stats["works"].values()), Counter())
                      for name in ("ichkil", "pilot", "combined")}
    stats["reports"] = len(seen)
    if frozen is not None:
        if len(seen) != 259:
            raise ValueError("reserve changed")
        return
    if stats["total"]["ichkil"]["exact"] != 5745 or stats["total"]["pilot"]["exact"] != 5151:
        raise ValueError("frozen results changed")


def main():
    runtime, library, output = sys.argv[1:4]
    frozen = json.loads(Path(sys.argv[4]).read_text()) if len(sys.argv) == 5 else None
    sys.path.insert(0, str(Path(runtime) / "tools/diacritics/train"))
    from arabic import prepare
    from devotional import EXPECTED
    from eval_arabic import Diacritizer
    torch.set_num_threads(1)
    groups, _ = prepare(Path("arabic-cache"))
    engines = []
    stats = {}
    try:
        for name, url in [
            ("ichkil", "ichkil-GGUF/resolve/main/ichkil-q8_0.gguf"),
            ("pilot", "CrispTashkeel-GGUF/resolve/78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf")]:
            path = Path(name + ".gguf")
            path.write_bytes(fetch("https://huggingface.co/cstr/" + url, EXPECTED[name]))
            engines.append(Diacritizer(library, str(path)))
        decide(groups, panel(Path("arabic-cache"), frozen is not None), engines, stats, frozen)
    finally:
        for engine in engines:
            engine.close()
    print(stats["total"])
    Path(output).write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
