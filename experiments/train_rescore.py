"""Fit compact vowel choices from screened lexical evidence and development scores."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from cache_placement import fingerprints, panels
from standalone import inputs
from test_vowel_spelling import rules

DIM = 27
LABEL = np.arange(1, 15)


def sparse_table(path, output):
    # Reuse the standalone trainer's count format. Only recurring evidence is exported.
    table = {}
    kept = []
    with path.open() as stream:
        version, size = next(stream).split()
        if version != "crisp-tashkeel-context-1":
            raise ValueError("unexpected count table")
        for i, line in enumerate(stream, 1):
            key, length, values = line.split(maxsplit=2)
            fields = values.split(" -1")
            if len(fields) != int(length)+1 or fields[-1].strip():
                raise ValueError("unaligned counts")
            support = sum(map(int, fields[0].split()[1::2]))
            if support < (8 if key[0] in "WD" else 16):
                continue
            kept.append(line)
            counts = np.zeros((int(length), 14), dtype=np.float64)
            for row, field in zip(counts, fields[:-1], strict=True):
                items = list(map(int, field.split()))
                for mark, count in zip(items[::2], items[1::2], strict=True):
                    if mark:
                        row[mark-1] = count
            table[key] = counts
        if i != int(size):
            raise ValueError("incomplete count table")
    output.write_text(f"{version} {len(kept)}\n"+"".join(kept))
    return table


def features(rows, a, b, table):
    n = len(a)
    x = np.zeros((n, 14, DIM))
    for k, scores in ((0, a), (4, b)):
        raw = scores[:, 1:].astype(np.float64)
        top = raw.max(1, keepdims=True)
        gap = np.maximum(raw-top, -12.)
        x[:, :, k] = gap
        x[:, :, k+1] = np.exp(gap)
        x[:, :, k+2] = LABEL == raw.argmax(1)[:, None]+1
        x[:, :, k+3] = gap*(top <= scores[:, :1])
    first, second = a.argmax(1), b.argmax(1)
    base = np.where((first != 0) & (second != 0), second, first)
    final = np.zeros(n, bool)
    gold = np.full(n, -100, int)
    starts = []
    group = np.zeros(n, int)
    pos = 0
    for report, (_, row) in enumerate(rows):
        for i, (w, ref) in enumerate(row):
            end = pos+len(w)
            starts.append(pos)
            s = slice(pos, end)
            final[end-1] = True
            group[s] = report
            if min(ref) >= 0 and max(ref):
                gold[s] = ref
            base[s] = rules(w, base[s], second[s])
            left = row[i-1][0] if i else "^"
            right = row[i+1][0] if i+1 < len(row) else "$"
            keys = ("W"+w, "L"+left+"."+w, "R"+w+"."+right, "T"+left+"."+w+"."+right, "D"+w)
            for k, key in enumerate(keys):
                counts = table.get(key)
                if counts is None:
                    continue
                offset = 12+3*k
                x[s, :, offset] = np.log1p(counts)
                x[s, :, offset+1] = counts/np.maximum(counts.sum(1, keepdims=True), 1)
                x[s, :, offset+2] = counts > 0
            pos = end
    if n != pos or a.shape != b.shape or not np.isfinite(x).all():
        raise ValueError("misaligned native features")
    x[:, :, 8] = LABEL == base[:, None]
    x[:, :, 9] = LABEL >= 8
    x[:, :, 10] = LABEL == 4
    x[:, :, 11] = ((LABEL >= 5) & (LABEL <= 7)) | (LABEL >= 12)
    return x, base, gold, final, group, np.asarray(starts)


def train(x, y, dim):
    data = torch.from_numpy(x[:, :, :dim]).contiguous()
    target = torch.from_numpy(y-1)
    w = torch.zeros(dim, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(data @ w, target, reduction="sum")+10*w.square().sum()
        loss.backward()
        return loss

    opt.step(objective)
    if not torch.isfinite(w).all():
        raise ValueError("nonfinite vowel fit")
    return np.pad(w.detach().numpy(), (0, DIM-dim))


def decode(x, base, final, weights):
    output = base.copy()
    for ending, w in enumerate(weights):
        valid = (final == ending) & (base > 0)
        if w.any():
            output[valid] = (x[valid] @ w).argmax(1)+1
    return output


def select(prepared):
    x, base, gold, final, group, starts = prepared
    valid = (base > 0) & (gold > 0)
    # A report has a single fold even when it runs over several inference windows.
    versions = {"base": base}
    sizes = dict(neural=12, counts=DIM)
    for name, dim in sizes.items():
        pred = base.copy()
        for fold in range(5):
            for ending in (0, 1):
                fit = valid & (group % 5 != fold) & (final == ending)
                test = (base > 0) & (group % 5 == fold) & (final == ending)
                w = train(x[fit], gold[fit], dim)
                pred[test] = (x[test] @ w).argmax(1)+1
        versions[name] = pred
    scores = {}
    for inside, ending in product(versions, repeat=2):
        tags = np.where(final, versions[ending], versions[inside])
        scores[inside+"/"+ending] = int(np.logical_and.reduceat(tags == gold, starts).sum())
    selected = max(scores, key=scores.get)
    fitted = {"base": np.zeros((2, DIM))}
    for name, dim in sizes.items():
        w = fitted[name] = np.zeros((2, DIM))
        for end in (0, 1):
            fit = valid & (final == end)
            w[end] = train(x[fit], gold[fit], dim)
    return fitted, dict(folds=5, exact=scores, selected=selected, labels=int(valid.sum()))


def combine(fitted, pair):
    inside, ending = pair.split("/")
    return np.stack((fitted[inside][0], fitted[ending][1]))


def measure(rows, before, predicted, counts):
    pos = 0
    for book, row in rows:
        work = counts.setdefault(book, Counter())
        work["reports"] += 1
        for word, ref in row:
            s = slice(pos, pos+len(word))
            pos += len(word)
            if min(ref) < 0 or not max(ref):
                continue
            old, new = before[s].tolist(), predicted[s].tolist()
            work.update(words=1, baseline=int(old == ref), rescored=int(new == ref),
                        fixed=int(old != ref == new), lost=int(old == ref != new), changed=int(old != new),
                        inside=int(new[:-1] == ref[:-1]), prior_inside=int(old[:-1] == ref[:-1]),
                        ending=int(new[-1] == ref[-1]), prior_ending=int(old[-1] == ref[-1]))
    if pos != len(predicted) or not np.array_equal(before == 0, predicted == 0):
        raise ValueError("mark placement changed")


def verify(rows, expected, root, filename):
    from arabic import words
    cmd = ["bash", "restore_arabic.sh", "--rescore", root] if filename == "vowels.txt" else [
        "./crispnlp-tashkeel", "--rescore", root/filename, root/"evidence.txt",
        root/"pilot.gguf", root/"reviser.gguf"]
    text = subprocess.check_output(cmd, input=inputs(rows), text=True)
    pos = 0
    for (_, row), line in zip(rows, text.splitlines(), strict=True):
        for (word, _), (w, labels) in zip(row, words(line), strict=True):
            if word != w or list(labels) != expected[pos:pos+len(w)].tolist():
                raise ValueError(f"native decision differs at offset {pos}")
            pos += len(w)
    if pos != len(expected):
        raise ValueError("missing letters")
    return pos


def main():
    runtime, data, root, cache, source = sys.argv[1:]
    runtime, data, root = map(Path, (runtime, data, root))
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    scores = np.load(cache, allow_pickle=False)
    files = fingerprints(root)
    if any(scores[k] != v for k, v in files.items()):
        raise ValueError("compact weights changed")
    if (data/"sources.json").read_bytes() != (root/"sources.json").read_bytes():
        raise ValueError("training split changed")
    table = sparse_table(Path(source), root/"evidence.txt")
    output = dict(files=files, entries=len(table), panels={}, endings={}, ablation={}, live={})
    print("kept", len(table), flush=True)
    for name, rows in panels(runtime, data):
        if hashlib.sha256(inputs(rows).encode()).hexdigest() != scores[name]:
            raise ValueError("input panel changed")
        a, b = scores[name+"_a"], scores[name+"_b"]
        if name == "dev":
            fitted, output["selection"] = select(features(rows, a, b, table))
            print(output["selection"], flush=True)
            grid = output["selection"]["exact"]
            full = output["selection"]["selected"]
            endings = max((key for key in grid if key.startswith("base/")), key=grid.get)
            output["selection"]["endings"] = endings
            for key, path in ((full, "vowels.txt"), (endings, "endings.txt")):
                np.savetxt(root/path, combine(fitted, key), header="crisp-vowels-1", comments="")
            continue
        result = output["panels"][name] = {}
        pos = 0
        alternate = output["endings"][name] = {}
        trials = output["ablation"][name] = Counter()
        predictions, finals = [], []
        for start in range(0, len(rows), 32):
            batch = rows[start:start+32]
            end = pos+sum(len(w) for _, row in batch for w, _ in row)
            x, base, _, final, _, _ = features(batch, a[pos:end], b[pos:end], table)
            versions = {k: decode(x, base, final, w) for k, w in fitted.items()}
            gold = np.array([label for _, row in batch for w, ref in row
                             for label in (ref if min(ref) >= 0 and max(ref) else [-100]*len(w))])
            starts = np.r_[0, np.flatnonzero(final)[:-1]+1]
            for key in grid:
                left, right = key.split("/")
                out = np.where(final, versions[right], versions[left])
                trials[key] += int(np.logical_and.reduceat(out == gold, starts).sum())
                if key == full:
                    measure(batch, base, out, result)
                    predictions.append(out)
                if key == endings:
                    measure(batch, base, out, alternate)
                    finals.append(out)
            pos = end
        if pos != len(a):
            raise ValueError("unexpected score count")
        if name != "uyun":
            output["live"][name] = verify(rows, np.concatenate(predictions), root, "vowels.txt")
            verify(rows, np.concatenate(finals), root, "endings.txt")
        print(name, sum(result.values(), Counter()), flush=True)
    for filename in ("vowels.txt", "evidence.txt", "endings.txt"):
        blob = (root/filename).read_bytes()
        files[filename] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
    (root/"rescore.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
