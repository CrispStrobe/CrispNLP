"""Fit complete-reading preferences and verify the C++ decoder on the same reports."""

import argparse
import gc
import numpy as np
from pathlib import Path
import math, json, subprocess, sys
from collections import Counter, defaultdict
from standalone import inputs, records, decode, score_outputs
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("binary")
    parser.add_argument("--words", action="store_true")
    args = parser.parse_args()
    runtime, data, model, binary = args.runtime, args.data, args.model, args.binary
    sys.path.insert(0, str(runtime / "tools/diacritics/train"))
    from arabic import words

    if (data / "sources.json").read_bytes() != (model / "sources.json").read_bytes():
        raise ValueError("split changed")
    prefix = "words" if args.words else "patterns-network"
    params = model / (prefix + "-weights.txt")

    torch.set_num_threads(2)
    weights = np.loadtxt(params)
    cmd = [
        binary,
        model / "pilot.gguf",
        model / "readings.txt",
        "--features",
        model / "patterns.bin",
        model / "network.bin",
    ]
    if args.words:
        cmd.append(model / "words.bin")
    freq = defaultdict(Counter)

    def corpus():
        with (data / "fit.txt").open() as stream:
            for line in stream:
                src, text = line.split("\t")
                yield src, [(w, tuple(y) if min(y) >= 0 and max(y) > 0 else ()) for w, y in decode(text)]

    for src, row in corpus():
        for w, y in row:
            if y:
                freq[w][y] += 1

    def keys(src, row, i):
        w, c = row[i]
        yield "A"
        if src != "hadith":
            yield "D"
        for k in (-2, -1, 1, 2):
            j = i + k
            if not (0 <= j < len(row)):
                yield (k, "#")
                continue
            a, b = row[j]
            yield k, a
            if b:
                yield k, b[-1]
                if abs(k) == 1:
                    yield k, a, b
                    yield k, b
                    yield k, a[0], b[0], b[-1]
                    yield k, a[-1], b[-1]
                    yield k, a[:2], b[:2]
        if 0 < i < len(row) - 1 and row[i - 1][1] and row[i + 1][1]:
            yield 0, row[i - 1][1][-1], row[i + 1][1][-1]

    counts = defaultdict(Counter)

    def keynum(key):
        if key == "A":
            return 0
        if key == "D":
            return 1
        if key[0] == 0:
            return 2
        if len(key) == 2:
            t = 0 if isinstance(key[1], str) else 1 if isinstance(key[1], int) else 2
            return 3 + t + (3 if abs(key[0]) == 2 else 0)
        if len(key) == 4:
            return 9
        if isinstance(key[-1], int):
            return 10
        return 11 if len(key[1]) <= 2 else 12

    for src, row in corpus():
        for i, (w, y) in enumerate(row):
            if not y or len(freq[w]) < 2 or freq[w].total() < 10:
                continue
            for key in keys(src, row, i):
                counts[w, key][y] += 1
    print("entries", len(counts), flush=True)

    def score(rows):
        raw = subprocess.check_output(cmd, input=inputs(rows).encode())
        x = np.frombuffer(raw, dtype="<f4").reshape(-1, 15, len(weights[0]))
        p = 0
        for book, row in rows:
            scores = []
            for w, y in row:
                q = p + len(w)
                s = x[p:q] @ weights[0]
                s[-1] = x[q - 1] @ weights[1]
                scores.append(s - s.max(1, keepdims=True))
                p = q
            guess = [(w, tuple(s.argmax(1).tolist())) for (w, _), s in zip(row, scores)]
            for i, ((w, y), s) in enumerate(zip(row, scores)):
                if min(y) < 0 or not max(y):
                    continue
                base = guess[i][1]
                C = (
                    [base] + [a for a in freq[w] if a != base]
                    if len(freq[w]) >= 2 and freq[w].total() >= 10
                    else [base]
                )
                F = np.zeros((len(C), 43))
                if len(C) > 1:
                    for j, a in enumerate(C):
                        v = s[np.arange(len(w)), a]
                        F[j, :4] = [v[:-1].sum(), v[-1], int(a[:-1] == base[:-1]), int(a[-1] == base[-1])]
                    for key in keys("dev", guess, i):
                        hist = counts.get((w, key))
                        if not hist or hist.total() < 2:
                            continue
                        u = 4 + 3 * keynum(key)
                        for j, a in enumerate(C):
                            n = hist[a]
                            F[j, u : u + 3] += [math.log1p(n), n / (hist.total() + 1), n > 0]
                yield F, C, C.index(tuple(y)) if tuple(y) in C else -1
        assert p == len(x)

    dev = [(f, y) for f, _, y in score(list(records(data / "dev.txt"))) if y >= 0 and len(f) > 1]
    n = max(len(f) for f, y in dev)
    x = torch.tensor(np.stack([np.pad(f, [(0, n - len(f)), (0, 0)]) for f, y in dev]))
    y = torch.tensor([y for f, y in dev])
    mask = torch.tensor([[0.0 if j < len(f) else -1e6 for j in range(n)] for f, y in dev])
    w = torch.zeros(43, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        val = torch.nn.functional.cross_entropy(x @ w + mask, y, reduction="sum") + 10 * w.square().sum()
        val.backward()
        return val

    opt.step(loss)
    a = w.detach().numpy()
    print("dev", len(y), int((y == 0).sum()), int((((x @ w + mask).argmax(-1)) == y).sum()), flush=True)

    def digits(sequence):
        return "".join(format(i, "x") for i in sequence)

    def text_key(key):
        if isinstance(key, str):
            return key
        k, *args = key
        prefix = str(k) + ":"
        if k == 0:
            return prefix + digits(args)
        if len(args) == 1:
            item = args[0]
            if isinstance(item, str):
                return prefix + item
            if isinstance(item, int):
                return prefix + "." + digits(args)
            return prefix + ":" + digits(item)
        if isinstance(args[-1], int):
            return prefix + args[0] + "." + digits(args[1:])
        return prefix + args[0] + ":" + digits(args[1])

    def export(path, a):
        size = sum(hist.total() >= 2 for hist in counts.values())
        with path.open("w") as stream:
            print("crisp-readings-1", size, *a[:4].tolist(), file=stream)
            for (word, key), hist in counts.items():
                total = hist.total()
                if total < 2:
                    continue
                u = 4 + 3 * keynum(key)
                row = [word + "/" + text_key(key)]
                for reading, n in hist.items():
                    value = a[u] * math.log1p(n) + a[u + 1] * n / (total + 1) + a[u + 2]
                    row.extend([digits(reading), str(float(value))])
                print(*row, file=stream)
        return size

    reference = {}
    for name in ["initial", "fresh", "reserve"]:
        reference[name] = [
            C[int((f @ a).argmax())] for f, C, _ in score(list(records(data / (name + ".txt"))))
        ]
    path = model / "rank.txt"
    result = dict(
        weights=a.tolist(), entries=export(path, a), table_bytes=path.stat().st_size, fit_candidates=len(y)
    )
    old = json.loads((model / (prefix + "-context.json")).read_text())
    del counts
    gc.collect()
    styled = {}
    for name in ["initial", "fresh", "reserve"]:
        rows = list(records(data / (name + ".txt")))

        def run(options):
            return subprocess.check_output(
                [binary] + options + cmd[1:3] + [params] + cmd[4:], input=inputs(rows), text=True
            )

        before = run([])
        after = run(["--rank", path])
        checked = 0
        for (_, row), line in zip(rows, after.splitlines(), strict=True):
            for (form, gold), (word, reading) in zip(row, words(line.split("\t")[1]), strict=True):
                if min(gold) < 0 or not max(gold):
                    continue
                if form != word or tuple(reading) != reference[name][checked]:
                    raise ValueError(f"{name} candidate mismatch at {checked}")
                checked += 1
        assert checked == len(reference[name])
        result[name] = score_outputs(rows, after, baseline=before)
        for book, work in result[name]["works"].items():
            if work["previous"] != old[name]["works"][book]["standalone"]:
                raise ValueError("base decoder changed")
        result[name]["matched"] = checked
        styled[name] = score_outputs(rows, run(["--explicit-la", "--rank", path]), baseline=after)
    (model / "rank.json").write_text(json.dumps(result, indent=2) + "\n")
    (model / "rank-style.json").write_text(json.dumps(styled, indent=2) + "\n")


if __name__ == "__main__":
    main()
