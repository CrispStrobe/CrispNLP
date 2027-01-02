"""Fit Arabic component POS on reviewed IAHLT news and score the same literal spans."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from arabic_passage_audit import SHA, source_rows
from check_learned_splits import BINARY, MODEL, blocks, check, digest, partition, read, signature, ud
from check_names import run
from check_passage_pos import evaluate
from check_pud_tags import compare, component_rows
from check_surface_names import references

PINS = {
    "train": "acc0e91801a56e819351d67e676ad1895dc7762a8584745a10fd6cf113d98381",
    "dev": "594eb238a77e7ebce9a19b666b654d604ccf00a3579ba781ce41724c15a7fb5a",
    "test": "d5d0b00933ed20ecc6f47345160bb4dc31e82198f7f60bedcccf6fe9bf3a8e7d",
}
TAGS = set("ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X".split())


def align(text, copies):
    # Map exact character runs back to original UTF-8 bytes. Never manufacture
    # a boundary through a restored letter or a space.
    offsets, chars = [], []
    cursor = 0
    for ch in text:
        end = cursor + len(ch.encode())
        if not ch.isspace():
            offsets.append((cursor, end))
            chars.append(ch)
        cursor = end
    forms = [f for f, _ in copies[0]]
    ref = "".join(forms)
    match = SequenceMatcher(None, ref, "".join(chars), autojunk=False)
    mapping = {a+i: b+i for a, b, n in match.get_matching_blocks() for i in range(n)}
    result, start = {}, 0
    for j, form in enumerate(forms):
        stop = start + len(form)
        labels = {row[j][1] for row in copies}
        if start in mapping and mapping.get(stop-1) == mapping[start]+len(form)-1 and len(labels) == 1:
            tag = labels.pop()
            a, b = offsets[mapping[start]][0], offsets[mapping[stop-1]][1]
            if tag in TAGS and text.encode()[a:b].decode() == form:
                # The reference usually separates the article. Offer the nominal
                # label on the same literal article+stem interval as the GGUF.
                if j and forms[j-1] == "ال" and all(c[j-1][1] == "DET" for c in copies):
                    article = (a-len("ال".encode()), a)
                    if result.get(article) == "DET" and tag in {"NOUN", "PROPN", "ADJ"}:
                        del result[article]
                        a = article[0]
                result[a,b] = tag
        start = stop
    return result


def prepare(dest, tests, passages):
    held, phrases, documents = set(), set(), set()

    def reserve(text):
        words, grams = signature("# text = "+text)
        held.add(words)
        phrases.update(grams)

    for data in tests.values():
        for block in blocks(data):
            words, grams = signature(block)
            held.add(words)
            phrases.update(grams)
    for row in passages:
        reserve(row.text)
    panels, summary = {}, {}
    for part in ("test", "dev", "train"):
        path = Path("ar_iahlt-ud-"+part+".conllu")
        check(digest(path) == PINS[part], "unexpected IAHLT file")
        groups, texts = defaultdict(list), {}
        for block in blocks(path.read_text()):
            meta = dict(re.findall(r"^# (.*?) = (.*)$", block, re.M))
            key = meta["doc_id"], meta["parnumber"], meta["sentnumber"]
            text = meta["text"].replace("\t", " ")
            texts.setdefault(key, set()).add(text)
            seq = [line.split("\t") for line in block.splitlines() if not line.startswith("#")]
            groups[key].append([(r[1], r[3]) for r in seq if r[0].isdigit()])
        docs = {k[0] for k in groups}
        check(not docs & documents, "shared IAHLT document")
        documents.update(docs)
        panel, skipped, seen = [], Counter(), set()
        for key, copies in groups.items():
            if len(texts[key]) != 1 or len({tuple(w for w, _ in c) for c in copies}) != 1:
                skipped["inconsistent"] += 1
                continue
            text = next(iter(texts[key]))
            words, grams = signature("# text = "+text)
            if part != "test" and (not words or words in seen or words in held or phrases & grams):
                skipped["overlap_or_duplicate"] += 1
                continue
            gold = align(text, copies)
            if not gold:
                skipped["unmapped"] += 1
                continue
            seen.add(words)
            panel.append((key[0], text, gold))
        # Reserve even excluded sentences for the following split.
        for variants in texts.values():
            for text in variants:
                reserve(text)
        summary[part] = dict(sha=PINS[part], articles=len(docs), groups=len(groups), retained=len(panel),
                             skipped=skipped, tags=Counter(tag for _, _, gold in panel for tag in gold.values()))
        panels[part] = panel
        if part != "test":
            output = dest/(part+".tsv")
            with output.open("w") as stream:
                for doc, text, gold in panel:
                    labels = " ".join(f"{a} {b} {tag}" for (a,b), tag in sorted(gold.items()))
                    print(doc, text, labels, sep="\t", file=stream)
            summary[part]["prepared"] = digest(output)
    return panels, summary


def exact(rows, flags, options=()):
    counts, by_tag, per_doc = Counter(), defaultdict(Counter), defaultdict(Counter)
    texts = [text for _, text, _ in rows]
    for (doc, text, gold), old, new in zip(rows, run(texts, "components", *options),
                                           run(texts, "components", *options, *flags), strict=True):
        partition(text, old)
        partition(text, new)
        counts["labels"] += len(gold)
        for a,b in zip(old, new, strict=True):
            left, right = a["upos"], b["upos"]
            check(dict(a, upos=right) == b, "changed component boundary")
            ref = gold.get((a["start_byte"], a["end_byte"]))
            if ref:
                for stats in (counts, per_doc[doc]):
                    stats.update(matched=1, before=int(left == ref), after=int(right == ref))
            if left != right:
                outcome = ("unscored" if ref is None else "fixed" if ref == right else
                           "lost" if ref == left else "still_wrong")
                by_tag[left+">"+right][outcome] += 1
                counts[outcome] += 1
    check(counts["after"]-counts["before"] == counts["fixed"]-counts["lost"], "effect count mismatch")
    return dict(counts=counts, effects=by_tag, articles=sorted(per_doc.values(), key=lambda c: c["matched"]))


def build_union(dest, tests):
    from check_name_pair import HEADER, build
    from check_name_net import auxiliary
    from check_union_names import UNION
    prior = read(Path("validation/union-names/union.json"))
    reserve = [r for k in ("iahlt", "ar_pud", "padt") for r in references(k)[0]]
    with ThreadPoolExecutor(2) as pool:
        larger = pool.submit(subprocess.run, [sys.executable, "scripts/check_union_names.py", dest, "--train-extra"],
                             check=True)
        learned = pool.submit(auxiliary, tests)
        pair, _ = build(dest, reserve)
        larger.result()
        path = dest/"union.names"
        path.write_bytes(UNION+pair[-1].read_bytes()[len(HEADER):]+(dest/"extra/ar.names").read_bytes())
        check(digest(path) == prior["union"]["model"], "union changed")
        return ["--resolve-names", "--name-model", path, "--pud-tags=context", *learned.result()]


def main(args):
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    pins = read(Path("validation/names/names.json"))
    prior = read(Path("validation/nominal-context/general.json"))
    check(digest(MODEL) == pins["model"] and digest(args.archive) == SHA, "changed GGUF or passages")
    tests = {k: ud.read_pinned(Path("data"), pins[k]["reference"])[".conllu"] for k in ("ar_pud", "padt")}
    passages, _ = source_rows(args.archive)
    panels, sources = prepare(dest, tests, passages)
    model = dest/"ar.news-pos"
    flags = ["--news-pos", model]
    report = dict(sources=sources, gguf=pins["model"], scorer=digest(Path(__file__)),
                  runtime=digest(Path("src/news_pos.cpp")), projection=digest(Path("src/document.cpp")))
    output = dest/"news.json"

    def save():
        output.write_text(json.dumps(report, indent=2)+"\n")

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(build_union, dest, tests) if args.extended else None
        save()
        cmd = [BINARY, "train-news-pos", "ar", MODEL, dest/"train.tsv", dest/"dev.tsv"]
        with model.open("wb") as stream:
            log = subprocess.run(cmd, check=True, stdout=stream, stderr=subprocess.PIPE, text=True)
        record = next(line for line in log.stderr.splitlines() if line.startswith("news-samples "))
        rules = {a+">"+b:int(m) for _,a,b,m in (line.split() for line in model.read_text().splitlines()
                                                  if line.startswith("M "))}
        report.update(model=digest(model), size=model.stat().st_size, fit=record, margins=rules)
        save()
        report["seal"] = digest(output)
        print(record, rules, flush=True)
        cli = [BINARY, "analyze", "ar", "--model", MODEL, "--format", "components"]
        sample = panels["dev"][0][1]
        base = subprocess.check_output([*cli, sample])
        off = subprocess.check_output([*cli, "--news-pos", "missing", sample],
                                      env=dict(os.environ, CRISPNLP_EXTENSIONS="0"))
        check(base == off, "disabled extensions changed components")
        for lang, fmt in (("la","components"),("ar","json"),("ar","native"),("ar","conllu")):
            invalid = [BINARY, "analyze", lang, "--format", fmt, *flags, sample]
            result = subprocess.run(invalid, capture_output=True)
            check(result.returncode and b"--news-pos requires" in result.stderr, "bad format accepted")
        for key in ("dev", "test"):
            report[key] = exact(panels[key], flags)
            print(key, report[key]["counts"], flush=True)
            save()
        opts = ["--resolve-names=per-loc-org", "--pud-tags=context"]
        report["test_context"] = exact(panels["test"], flags, opts)
        report["passages"] = evaluate(passages, "components", dict(native=[], news=flags))
        save()

        def score(key, data, ref, extra):
            result = report[key] = compare(data, ref, extra, alternative=[*extra, *flags], allowed=set(rules))
            print(key, result["effects"], flush=True)
            save()

        groups = {k: component_rows(v) for k,v in tests.items()}
        for k in tests:
            score(k, groups[k], pins[k]["baseline"], [])
        score("context", groups["ar_pud"], prior["standalone"]["selected"], opts)
        if future:
            union = read(Path("validation/union-names/union.json"))
            score("union", groups["ar_pud"], union["union_learned"]["selected"], future.result())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--archive", type=Path, default=Path("arabic-audit.zip"))
    parser.add_argument("--extended", action="store_true")
    main(parser.parse_args())
