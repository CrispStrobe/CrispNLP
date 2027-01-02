"""Rebuild just the Arabic neural name model and verify its three CLI outputs."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess

from check_name_net import BASE, BINARY, MODEL, NETWORK, NEURAL, WORK, check, digest, fit, read, references, run
from check_learned_splits import partition


def validate(flags=NEURAL, baseline=BASE):
    args = [BINARY, "analyze", "ar", "--model", MODEL]
    sample = "سافر محمد من دمشق إلى بغداد. زار أحمد باريس ولندن ونيويورك وواشنطن."
    for invalid in (["--name-model", NETWORK], ["--format", "native", *flags]):
        check(subprocess.run([*args, *invalid, sample], capture_output=True).returncode, "accepted invalid format")
    plain = subprocess.check_output([*args, sample], env=dict(os.environ, CRISPNLP_EXTENSIONS="0"))
    off = subprocess.check_output([*args, *flags, sample], env=dict(os.environ, CRISPNLP_EXTENSIONS="0"))
    check(plain == off, "disabled extensions changed document")
    texts = [sample, "📜 زارت ليلى تونس ثم سافرت إلى بيروت.", "كتب الصحفي مقالاً عن الاقتصاد."]
    # Exercise some actual held-out changes when they are present.
    texts += [r.text for r in references("ar_pud")[0][:100]]
    ordinary = run(texts, "json", *baseline)
    resolved = run(texts, "json", *flags)
    before = run(texts, "components", *baseline)
    after = run(texts, "components", *flags)
    raw = subprocess.check_output([*args, "--format", "conllu", "--lines", *flags],
                                  input=("\n".join(texts)+"\n").encode())
    fields = iter(line.split("\t") for line in raw.decode().splitlines() if line and not line.startswith("#"))
    changed = tokens = 0
    for text, old, new, a, b in zip(texts, ordinary, resolved, before, after, strict=True):
        check(new["native"] == old["native"] and new["entities"] == old["entities"], "native changes")
        partition(text, b)
        promoted = set()
        for x, y in zip(a, b, strict=True):
            if x != y:
                check(dict(x, upos="PROPN") == y, "changed spelling or boundaries")
                promoted.add(y["token"])
        for i, (t, first, last) in enumerate(zip(new["native"]["tokens"], old["readings"],
                                                new["readings"], strict=True)):
            left, right = first.get("upos", t["pos"]), last.get("upos", t["pos"])
            check((left != right) == (i in promoted), "word and component names disagree")
            row = next(fields)
            offsets = f'StartByte={t["start"]}|EndByte={t["end"]}'
            check(len(row) == 10 and row[1] == t["text"] and row[3] == (right or "_")
                  and row[9].split("|SpaceAfter")[0] == offsets, "JSON and CoNLL-U disagree")
            tokens += 1
            changed += left != right
    check(next(fields, None) is None, "extra CoNLL-U rows")
    return dict(lines=len(texts), tokens=tokens, promoted=changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prior = read(Path("validation/names/names.json"))
    check(digest(MODEL) == prior["model"], "wrong Arabic Q8")
    WORK.mkdir(exist_ok=True, parents=True)
    reserve = [row for key in ("iahlt", "ar_pud", "padt") for row in references(key)[0]]
    report, _ = fit(reserve)
    checks = validate()
    args.destination.mkdir(parents=True, exist_ok=True)
    output = args.destination / "ar.names.gz"
    with output.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as packed:
        packed.write(NETWORK.read_bytes())
    check(gzip.decompress(output.read_bytes()) == NETWORK.read_bytes(), "gzip mismatch")
    receipt = dict(fit=report, gguf=digest(MODEL), checks=checks, gzip=digest(output), size=output.stat().st_size)
    (args.destination/"rebuild.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print("verified model", checks, flush=True)


if __name__ == "__main__":
    main()
