"""Fit the optional C++ PADT clitic model and score literal component changes on two UD panels."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import subprocess
import sys
import unicodedata

from check_names import BINARY, MODEL, check, digest, read, run, ud

OUT = Path("out/local/learned")
CLITICS = OUT / "ar.clitics"
SOURCE = Path("inputs/ud/ar_padt-ud-train.conllu")
DEV = Path("inputs/ud/ar_padt-ud-dev.conllu")
PRIOR = Path("validation/names/names.json")


def blocks(text):
    return re.split(r"\n[ \t]*\n+", text.strip())


def signature(block):
    # Use the original untokenized line so reference clitic conventions do
    # not themselves create different overlap signatures.
    text = next(line[9:] for line in block.splitlines() if line.startswith("# text = "))
    text = "".join(c for c in unicodedata.normalize("NFKC", text)
                   if c != "ـ" and not unicodedata.category(c).startswith("M"))
    words = tuple(re.findall(r"\w+", text.casefold()))
    return words, {words[i:i+5] for i in range(len(words)-4)}


def train(tests):
    for line in Path("data/padt.tsv").read_text().splitlines():
        name, _, _, sha, _ = line.split()
        check(digest(SOURCE.parent / name) == sha, "unexpected PADT input")
    held = set()
    fragments = set()
    for corpus in [DEV.read_text(), *tests.values()]:
        for block in blocks(corpus):
            words, grams = signature(block)
            held.add(words)
            fragments.update(grams)
    OUT.mkdir(parents=True, exist_ok=True)
    fit = OUT / "fit.conllu"
    counts = Counter()
    with fit.open("w") as stream:
        for block in blocks(SOURCE.read_text()):
            words, grams = signature(block)
            if not words or words in held:
                counts["empty_or_duplicate"] += 1
            elif not fragments.isdisjoint(grams):
                counts["fragment"] += 1
            else:
                counts["kept"] += 1
                stream.write(block+"\n\n")
    print("screened", counts, flush=True)
    with CLITICS.open("wb") as stream:
        subprocess.run([BINARY, "train-clitics", "ar", fit], stdout=stream, check=True)
    print("trained", CLITICS.stat().st_size, flush=True)
    return dict(screen=counts, fit=digest(fit), model=digest(CLITICS), bytes=CLITICS.stat().st_size,
                train=digest(SOURCE), dev=digest(DEV))


def partition(text, parts):
    predictions = set()
    source = text.encode()
    end = 0
    parent = -1
    for part in parts:
        a, b = part["start_byte"], part["end_byte"]
        check(end <= a < b and not source[end:a].decode().strip() and
              source[a:b].decode() == part["text"], "component offset changed")
        check(part["token"] == parent + 1 or (parent >= 0 and part["token"] == parent and a == end),
              "invalid component parent")
        predictions.add((a, b, part["upos"]))
        end, parent = b, part["token"]
    check(not source[end:].decode().strip(), "missing final token")
    return predictions


def per_token(parts):
    result = defaultdict(list)
    for p in parts:
        result[p["token"]].append((p["text"], p["upos"]))
    return result


def compare(doc, before, after, changes):
    raw = per_token(before)
    actual = per_token(after)
    proposed = defaultdict(list)
    for part in doc["words"]:
        proposed[part["token"]].append((part["form"], part["upos"]))
    check(raw.keys() == actual.keys() == proposed.keys() == set(range(len(doc["native"]["tokens"]))),
          "parent mismatch")
    for i, t in enumerate(doc["native"]["tokens"]):
        group = proposed[i]
        expected = raw[i]
        check("".join(w for w, _ in raw[i]) == t["text"], "native word mismatch")
        if "".join(w for w, _ in group) != t["text"]:
            outcome = "restored"
        elif [w for w, _ in group] == [w for w, _ in raw[i]]:
            outcome = "same"
        elif len(group) == 1:
            outcome = "joined"
            expected = [(t["text"], t["pos"])]
        elif any(not w or pos in ("", "_") for w, pos in group):
            outcome = "missing_tag"
        else:
            outcome = "added" if len(raw[i]) == 1 else "replaced"
            expected = group
        check(actual[i] == expected, "learned projection disagrees with expansion")
        changes[outcome] += 1


def evaluate(text, prior):
    rows, _ = ud.dataset(text)
    groups = ud.ud_groups(text, rows)
    panel = [(r, g) for r, g in zip(rows, groups, strict=True) if r.spans is not None]
    modes = dict(baseline=[], resolved=["--resolve-names"], learned=["--learned-splits"],
                 learned_names=["--learned-splits", "--resolve-names"])
    totals = {k: Counter() for k in modes}
    changes = Counter()
    effects = Counter()
    for start in range(0, len(panel), 128):
        batch = panel[start:start+128]
        texts = [row.text for row, _ in batch]
        extra = ["--clitic-model", CLITICS]
        docs = run(texts, "json", *extra)
        arms = {k: run(texts, "components", *(extra if k.startswith("learned") else []), *args)
                for k, args in modes.items()}
        for i, (row, group) in enumerate(batch):
            compare(docs[i], arms["baseline"][i], arms["learned"][i], changes)
            gold, masked = set(), []
            for (a, b), pieces in zip(row.spans, group, strict=True):
                if not pieces:
                    masked.append((a, b))
                else:
                    gold.update((x, y, tag) for (x, y), tag in ud.wiki.component_offsets(a, pieces).items())
            spans = {}
            for key, arm in arms.items():
                pred = partition(row.text, arm[i])
                totals[key].update(ud.score(gold, masked, pred))
                spans[key] = {(a, b) for a, b, _ in pred}
            check(spans["baseline"] == spans["resolved"] and spans["learned"] == spans["learned_names"],
                  "name resolution changed boundaries")
            target = {(a, b) for a, b, _ in gold}
            effects["recovered"] += len(target & (spans["learned"] - spans["baseline"]))
            effects["lost"] += len(target & (spans["baseline"] - spans["learned"]))
    results = {k: ud.measurements(v) for k, v in totals.items()}
    for key in ("baseline", "resolved"):
        check(results[key] == prior[key], "archived scores changed")
    check(effects["recovered"] - effects["lost"] ==
          totals["learned"]["boundaries"] - totals["baseline"]["boundaries"], "boundary balance")
    return dict(sentences=len(panel), reference=prior["reference"], scores=results,
                decisions=changes, boundaries=effects)


if __name__ == "__main__":
    prior = read(PRIOR)
    check(digest(MODEL) == prior["model"], "wrong Arabic Q8")
    tests = {k: ud.read_pinned(Path("data"), prior[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    result = dict(runtime=digest(Path("src/document.cpp")), scorer=digest(Path(__file__)),
                  model=prior["model"], training=train(tests))
    for k, text in tests.items():
        result[k] = evaluate(text, prior[k])
        print(k, result[k]["boundaries"], flush=True)
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n")
