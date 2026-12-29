"""Measure exact-form lemma restoration on saved native predictions, without retraining."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import subprocess

from train_words import key, sentences


def lemma(form, script):
    remove, suffix = script.split(":", 1)
    return form[:len(form) - int(remove)] + suffix


def index(train, held, lang):
    counts = defaultdict(Counter)
    kept = 0
    for row in sentences(train):
        if key(row, lang) in held:
            continue
        kept += 1
        for form, (pos, edit, *_), _ in row:
            if pos and edit and pos not in ("PUNCT", "SYM"):
                counts[form, pos][lemma(form, edit)] += 1
    entries = {k: next(iter(c)) for k, c in counts.items() if len(c) == 1 and sum(c.values()) >= 2}
    return kept, entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("train")
    parser.add_argument("dev")
    parser.add_argument("binary")
    args = parser.parse_args()
    root = args.directory
    fit = json.loads((root / "words.json").read_text())
    native = json.loads((root / "native.json").read_text())
    lang = fit["language"]
    if fit["limit"] or lang != native["lang"]:
        raise ValueError("use a complete fit from the same language")
    rows = list(sentences(args.dev))
    kept, entries = index(args.train, {key(row, lang) for row in rows}, lang)
    if kept != fit["fit"] or len(rows) != fit["dev"]:
        raise ValueError("different split")
    path = root / "lemmas.tsv"
    with path.open("w") as out:
        print("crispnlp-lemmas-1", lang, sep="\t", file=out)
        for (form, pos), value in sorted(entries.items()):
            print(form, pos, value, sep="\t", file=out)
    before = (root / "decoded.conllu").read_text()
    after = subprocess.check_output([args.binary, lang, str(path)], text=True, input=before)
    counts = Counter(entries=len(entries), words=0, matched=0, changed=0)
    for row, left, right in zip(rows, before.strip().split("\n\n"), after.strip().split("\n\n"), strict=True):
        for (form, tags, _), a, b in zip(row, left.splitlines(), right.splitlines(), strict=True):
            old, new = a.split("\t"), b.split("\t")
            k = form, old[3]
            if old[1] != form or old[:2] != new[:2] or old[3:] != new[3:] or new[2] != entries.get(k, old[2]):
                raise ValueError("unexpected native reading")
            pos, edit, feats = tags[:3]
            if not edit or not pos or pos in ("PUNCT", "SYM"):
                continue
            counts["words"] += 1
            counts["matched"] += k in entries
            counts["changed"] += old[2] != new[2]
            expected = lemma(form, edit)
            for name, eligible in (("lemma", True), ("joint", (old[3], old[5]) == (pos, feats))):
                prior = eligible and expected == old[2]
                trial = eligible and expected == new[2]
                counts[name + "_before"] += prior
                counts[name + "_after"] += trial
                counts[name + "_corrected"] += trial and not prior
                counts[name + "_lost"] += prior and not trial
    for name in ("lemma", "joint"):
        if counts[name + "_before"] != native["scores"][name]:
            raise ValueError("native baseline changed")
    print(lang, counts, flush=True)
    (root / "restore.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
