"""Fit an Arabic placement prior on screened books and calibrate with cross-fitted dev scores."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import lightgbm as lgb
import numpy as np

from cache_placement import fingerprints, panels
from standalone import inputs, records
from test_vowel_spelling import rules

LETTER = {c: i for i, c in enumerate("ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة", 2)}


def context(word, tags):
    ids = [0, 0] + [LETTER[c] for c in word] + [0, 0]
    for i in range(len(word)):
        yield (*ids[i:i+5], i, len(word)-i-1, tags[i-1] if i else -1,
               tags[i+1] if i+1 < len(word) else -1)


def fit(x, y, trees, leaves, minimum):
    data = lgb.Dataset(x, label=y)
    return lgb.train(dict(objective="binary", num_threads=2, verbosity=-1, force_col_wise=True,
                          deterministic=True, num_leaves=leaves, max_depth=6, learning_rate=.12,
                          min_data_in_leaf=minimum, lambda_l2=1.), data, num_boost_round=trees)


def prior_model(path):
    features, labels = [], []
    words = 0
    for role, row in records(path):
        if role == "hadith":
            continue
        if role not in ("pilot", "related"):
            raise ValueError(role)
        for word, ref in row:
            if min(ref) >= 0 and max(ref):
                features.extend(context(word, ref))
                labels.extend(ref)
                words += 1
    if words != 400941:
        raise ValueError("unexpected screened book inventory")
    return fit(np.asarray(features, np.float32), np.asarray(labels) > 0, 80, 31, 50)


def margins(scores):
    ordered = np.sort(scores[:, 1:], axis=1)
    return [ordered[:, -1]-scores[:, 0], scores[:, 1:].argmax(1)+1, ordered[:, -1]-ordered[:, -2]]


def prepare(rows, a, b, prior):
    first, second = a.argmax(1), b.argmax(1)
    compact = np.where((first > 0) & (second > 0), second, first)
    marked = np.where(compact > 0, compact, b[:, 1:].argmax(1)+1)
    features, gold, fold, starts = [], [], [], []
    for group, (_, row) in enumerate(rows):
        for word, ref in row:
            pos = len(features)
            starts.append(pos)
            features.extend(context(word, compact[pos:pos+len(word)]))
            gold.extend(ref if min(ref) >= 0 and max(ref) else [-100]*len(word))
            fold.extend([group % 5]*len(word))
    x = np.asarray(features, np.float32)
    if a.shape != b.shape or a.shape != (len(x), 15) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid native scores")
    raw = prior.predict(x, raw_score=True, num_threads=2)
    x = np.column_stack([x, *margins(a), *margins(b), raw]).astype(np.float32)
    return x, np.array(gold), np.array(fold), np.array(starts), marked, compact, second


def spell(rows, labels, second):
    result = []
    for _, row in rows:
        for word, _ in row:
            s = slice(len(result), len(result)+len(word))
            result.extend(rules(word, labels[s], second[s]))
    return np.array(result)


def calibrate(rows, prepared):
    x, ref, fold, starts, marked, compact, second = prepared
    valid = ref >= 0

    def train(mask):
        return fit(x[mask], ref[mask] > 0, 55, 11, 20)

    scores = np.empty(len(x))
    for k in range(5):
        model = train(valid & (fold != k))
        scores[fold == k] = model.predict(x[fold == k], raw_score=True, num_threads=2)
    # Use whole word agreement after the same spelling rules. Break ties toward zero.
    trials = {}
    for threshold in (0, -.5, .5, -1, 1, -2, 2):
        tags = np.where(scores > threshold, marked, 0)
        correct = spell(rows, tags, second) == ref
        trials[str(threshold)] = int(np.logical_and.reduceat(correct, starts).sum())
    base = spell(rows, compact, second)
    return (train(valid), float(max(trials, key=trials.get)), trials,
            int(np.logical_and.reduceat(base == ref, starts).sum()))


def export(path, prior, model, threshold):
    def write(node):
        if "leaf_value" in node:
            print(-1, node["leaf_value"], file=stream)
            return
        if node["decision_type"] != "<=":
            raise ValueError("unexpected split")
        print(node["split_feature"], node["threshold"], file=stream)
        write(node["left_child"])
        write(node["right_child"])

    with path.open("w") as stream:
        print("crisp-placement-1", threshold, file=stream)
        for forest in (prior, model):
            trees = forest.dump_model()["tree_info"]
            print(len(trees), file=stream)
            for tree in trees:
                write(tree["tree_structure"])


def report(rows, compact, baseline, chosen):
    result = {}
    pos = 0
    for book, row in rows:
        work = result.setdefault(book, {"counts": Counter(), "extra": Counter(), "missing": Counter(),
                                        "extra_letters": Counter(), "missing_letters": Counter()})
        c = work["counts"]
        c["reports"] += 1
        for word, ref in row:
            s = slice(pos, pos+len(word))
            pos += len(word)
            if min(ref) < 0 or not max(ref):
                continue
            old, before, after = compact[s].tolist(), baseline[s].tolist(), chosen[s].tolist()
            c.update(words=1, compact=int(old == ref), spelling=int(before == ref), placement=int(after == ref),
                     changed=int(before != after), fixed=int(before != ref == after), lost=int(before == ref != after))
            for name, labels in (("before", before), ("after", after)):
                c[name+"_mask"] += all(bool(l) == bool(r) for l, r in zip(labels, ref))
            for i, (l, r) in enumerate(zip(before, ref)):
                if bool(l) != bool(r):
                    kind = "extra" if l else "missing"
                    side = "final" if i+1 == len(ref) else "internal"
                    work[kind][side + "-" + str(l or r)] += 1
                    work[kind+"_letters"][word[i]] += 1
    return result


def main():
    runtime, data, root, cache, binary = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    root, data = Path(root), Path(data)
    scores = np.load(cache, allow_pickle=False)
    files = fingerprints(root)
    if any(scores[k] != v for k, v in files.items()):
        raise ValueError("unexpected model")
    prior = prior_model(data/"fit.txt")
    path = root/"placement.txt"
    output = dict(files=files, panels={})
    for name, rows in panels(Path(runtime), data):
        if hashlib.sha256(inputs(rows).encode()).hexdigest() != scores[name]:
            raise ValueError("report order changed")
        a, b = scores[name+"_a"], scores[name+"_b"]
        prepared = prepare(rows, a, b, prior)
        if name == "dev":
            model, threshold, trials, base = calibrate(rows, prepared)
            export(path, prior, model, threshold)
            output.update(threshold=threshold, cross_validation=trials, dev_spelling=base,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
            print(trials, flush=True)
            continue
        x, _, _, _, marked, compact, second = prepared
        raw = model.predict(x, raw_score=True, num_threads=2)
        baseline = spell(rows, compact, second)
        placed = np.where(raw > threshold, marked, 0)
        chosen = spell(rows, placed, second)
        output["panels"][name] = report(rows, compact, baseline, chosen)
        print(name, [w["counts"] for w in output["panels"][name].values()], flush=True)
        diff = check_native(binary, root, rows, a, b, raw, placed, chosen, name == "fresh")
        output.setdefault("replay", {})[name] = dict(letters=len(raw), max_abs=diff)
    (root/"placement.json").write_text(json.dumps(output, indent=2, ensure_ascii=False)+"\n")


def check_native(binary, root, rows, a, b, raw, placed, chosen, live):
    import struct
    from arabic import words

    data = bytearray()
    pos = 0
    for _, row in rows:
        for word, _ in row:
            end = pos+len(word)
            data.extend(struct.pack("<I"+"i"*len(word), len(word), *(LETTER[c] for c in word)))
            data.extend(a[pos:end].tobytes())
            data.extend(b[pos:end].tobytes())
            pos = end
    native = subprocess.check_output(["./test-placement", root/"placement.txt"], input=data)
    result = np.frombuffer(native, dtype=[("tag", "u1"), ("score", "<f8")])
    np.testing.assert_allclose(result["score"], raw, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(result["tag"], placed)
    if live:
        args = [binary, "--vowel-spelling", "--placement", root/"placement.txt",
                "--compact", root/"pilot.gguf", root/"reviser.gguf"]
        lines = subprocess.check_output(args, input=inputs(rows), text=True).splitlines()
        pos = 0
        for line, (_, row) in zip(lines, rows, strict=True):
            for (word, labels), (orig, _) in zip(words(line), row, strict=True):
                if word != orig or list(labels) != chosen[pos:pos+len(word)].tolist():
                    raise ValueError("native output mismatch")
                pos += len(word)
        if pos != len(chosen):
            raise ValueError("incomplete native output")
    return float(np.max(np.abs(raw-result["score"])))


if __name__ == "__main__":
    main()
