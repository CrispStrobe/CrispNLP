"""Fit C++ component POS rules on development only, then score fixed literal test intervals."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
import subprocess
import sys

from check_learned_splits import BINARY, CLITICS, DEV, OUT, blocks, check, digest, partition, read, signature, train, ud

PREVIOUS = Path("validation/learned-splits")


def screen(dev, tests, directory):
    # The selection step is supervised too. Screen the calibration data
    # independently of the earlier overlap screen on the splitter fit.
    held, fragments = set(), set()
    for corpus in tests.values():
        for block in blocks(corpus):
            words, grams = signature(block)
            held.add(words)
            fragments.update(grams)
    counts, seen = Counter(), set()
    path = directory / "component-pos-fit.conllu"
    with path.open("w") as stream:
        for block in blocks(dev.read_text()):
            words, grams = signature(block)
            if not words or words in held:
                counts["empty_or_test_match"] += 1
            elif not fragments.isdisjoint(grams):
                counts["test_fragment"] += 1
            elif words in seen:
                counts["duplicate"] += 1
            else:
                seen.add(words)
                counts["kept"] += 1
                stream.write(block+"\n\n")
    return path, counts


def calibrate(lang, model, clitics, calibration, directory):
    path = directory / (lang+".component-pos")
    args = [BINARY, "train-component-pos", lang, model, clitics, calibration]
    with path.open("wb") as target:
        process = subprocess.run(args, stdout=target, stderr=subprocess.PIPE, text=True)
    if process.returncode:
        raise RuntimeError(process.stderr[-1500:])
    scores = []
    counts = None
    for line in process.stderr.splitlines():
        if line.startswith("component-pos-examples "):
            counts = list(map(int, line.split()[1:]))
        if line.startswith("component-pos "):
            support, detailed, a, b = map(int, line.split()[1:])
            scores.append(dict(support=support, detailed=bool(detailed), net=[a, b]))
    check(counts and len(scores) == 4, "incomplete calibration")
    accepted = sum(line.startswith("+") for line in path.read_text().splitlines())
    report = dict(corpus=digest(calibration), sentences=counts[0], disagreements=counts[1],
                  folds=scores, rules=accepted, model=digest(path), bytes=path.stat().st_size)
    print("calibrated", counts, scores, accepted, flush=True)
    return path, report


def predict(args, texts):
    data = ("\n".join(texts)+"\n").encode()
    return [json.loads(line) for line in subprocess.check_output(args, input=data).splitlines()]


def intervals(documents):
    # No sentence-level substitution for missing or uninformative document IDs.
    if None in documents or len(documents) < 2:
        return None
    groups = list(documents.values())
    rng = random.Random(1701)
    samples = []
    for _ in range(2000):
        batch = rng.choices(groups, k=len(groups))
        denom = sum(c[0] for c in batch)
        if denom:
            samples.append(2*sum(c[1] for c in batch)/denom)
    samples.sort()
    return [samples[int((len(samples)-1)*q)] for q in (0.025, 0.975)]


def candidates(doc, parts):
    # Count every competing tag from an identical expansion, even when
    # the runtime would reject it as a suffix guess or unknown tag.
    groups, native = defaultdict(list), defaultdict(list)
    for w in doc["words"]:
        groups[w["token"]].append(w)
    for p in parts:
        native[p["token"]].append(p)
    check(groups.keys() == native.keys(), "word group mismatch")
    result = {}
    for i, words in groups.items():
        if [w["form"] for w in words] == [p["text"] for p in native[i]]:
            for w, p in zip(words, native[i], strict=True):
                result[p["start_byte"], p["end_byte"]] = w["upos"]
    return result


def evaluate(text, args, rules, archived):
    rows, _ = ud.dataset(text)
    groups = ud.ud_groups(text, rows)
    panel = [(r, g) for r, g in zip(rows, groups, strict=True) if r.spans is not None]
    totals = [Counter(), Counter()]
    effects, missed = Counter(), Counter()
    by_pair = defaultdict(Counter)
    alternatives = Counter()
    trace = args[:args.index("--format")] + ["--format", "json", "--clitic-model",
                                             args[args.index("--clitic-model")+1], "--lines"]
    docs = defaultdict(Counter)
    for start in range(0, len(panel), 160):
        batch = panel[start:start+160]
        texts = [row.text for row, _ in batch]
        before = predict(args, texts)
        after = predict([*args, "--component-pos", rules], texts)
        expanded = predict(trace, texts)
        for (row, group), a, b, doc in zip(batch, before, after, expanded, strict=True):
            votes = candidates(doc, a)
            gold, masked = {}, []
            for (x, y), pieces in zip(row.spans, group, strict=True):
                if not pieces:
                    masked.append((x, y))
                else:
                    gold.update(ud.wiki.component_offsets(x, pieces))
            labels = {(*span, pos) for span, pos in gold.items()}
            for total, parts in zip(totals, (a, b), strict=True):
                counted = ud.score(labels, masked, partition(row.text, parts))
                total.update(counted)
                if parts is a:
                    docs[row.work][0] += counted["gold"]+counted["predicted"]
            for old, new in zip(a, b, strict=True):
                check(dict(old, upos=new["upos"]) == new, "changed component alignment")
                pos = gold.get((old["start_byte"], old["end_byte"]))
                proposal = votes.get((old["start_byte"], old["end_byte"]))
                if pos is not None and old["upos"] != pos:
                    alternatives["correct" if proposal == pos else
                                 "unavailable" if proposal in ("", "_", None) else
                                 "agrees" if proposal == old["upos"] else "also_wrong"] += 1
                if old != new:
                    check(proposal == new["upos"], "unsupported change")
                if pos is not None and new["upos"] != pos:
                    missed[new["upos"]+">"+pos] += 1
                if old == new:
                    continue
                effect = ("unscored" if pos is None else "fixed" if pos == new["upos"] else
                          "lost" if pos == old["upos"] else "still_wrong")
                docs[row.work][1] += int(effect == "fixed")-int(effect == "lost")
                effects[effect] += 1
                by_pair[old["upos"]+">"+new["upos"]][effect] += 1
    base, selected = map(ud.measurements, totals)
    check(base == archived, "baseline changed")
    check(selected["correct"]-base["correct"] == effects["fixed"]-effects["lost"], "paired count mismatch")
    check(sum(missed.values()) == selected["boundaries"]-selected["correct"], "missed POS mismatch")
    check(sum(alternatives.values()) == base["boundaries"]-base["correct"], "proposal balance")
    limit = 2*(base["correct"]+alternatives["correct"])/(base["gold"]+base["predicted"])
    return dict(sentences=len(panel), baseline=base, selected=selected, effects=effects,
                alternatives=alternatives, two_tag_ceiling=limit,
                changes=by_pair, remaining=dict(sorted(missed.items(), key=lambda p: (-p[1], p[0]))[:20]),
                document_ids=len(set(docs)-{None}), missing_ids=None in docs, paired_delta_95=intervals(docs))


def main(lang, output):
    model = Path("inputs") / (lang+".gguf")
    reference = PREVIOUS / ("learned.json" if lang == "ar" else "hebrew.json")
    prior = read(reference)
    check(digest(model) == prior["model"], "wrong GGUF")
    if lang == "ar":
        tests = {k: ud.read_pinned(Path("data"), prior[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
        check(train(tests) == prior["training"], "different Arabic fit")
        clitics, dev, directory = CLITICS, DEV, OUT
    elif lang == "he":
        directory = Path("out/clitics")
        clitics = directory / "he.clitics"
        check(digest(clitics) == prior["clitics"], "different Hebrew fit")
        dev = directory / "calibration.conllu"
        pieces = []
        for key, path in (("knesset", Path("inputs/he-dev.conllu")), ("wiki", Path("inputs/wiki-dev.conllu"))):
            check(digest(path) == prior[key]["reference"], "wrong Hebrew development input")
            pieces.append(path.read_text().strip())
        dev.write_text("\n\n".join(pieces)+"\n\n")
        ud.read_pinned(Path("data"), prior["test"])
        htb = directory / "he_htb-screened.conllu"
        with htb.open("wb") as stream:
            subprocess.run(["build/crispnlp-prepare", "exclude", "he", "conllu",
                            "data/he_htb-ud-test.conllu", "inputs/he-all.conllu"], check=True, stdout=stream)
        check(digest(htb) == prior["he_htb"]["reference"], "HTB screen changed")
        tests = {"he_htb": htb.read_text()}
    else:
        raise ValueError("use ar or he")
    screened, counts = screen(dev, tests, directory)
    rules, calibration = calibrate(lang, model, clitics, screened, directory)
    calibration["screen"] = counts
    check(counts["kept"] == calibration["sentences"], "calibration size changed")
    report = dict(calibration=calibration, baseline=digest(reference), scorer=digest(Path(__file__)),
                  selector=digest(Path("src/component_pos.cpp")), runtime=digest(Path("src/document.cpp")))
    output.write_text(json.dumps(report, indent=2)+"\n")
    for key, corpus in tests.items():
        args = [BINARY, "analyze", lang, "--model", model, "--format", "components",
                "--clitic-model", clitics, "--learned-splits", "--lines"]
        if key == "ar_pud":
            args.append("--resolve-names")
        score = prior[key]["scores" if lang == "ar" else "learned"]
        if lang == "ar":
            score = score["learned_names" if key == "ar_pud" else "learned"]
        report[key] = evaluate(corpus, args, rules, score)
        print(key, report[key]["effects"], flush=True)
        output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
