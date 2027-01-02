"""Measure the existing Hebrew clitic model on source-aligned literal components."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from check_learned_splits import BINARY, check, compare, digest, partition, read, ud

MODEL = Path("inputs/he.gguf")
FIT = Path("inputs/he-all.conllu")
CLITICS = Path("out/clitics/he.clitics")


def predict(texts, fmt, *options):
    args = [BINARY, "analyze", "he", "--model", MODEL, "--format", fmt, "--lines", *options]
    raw = subprocess.check_output(args, input=("\n".join(texts)+"\n").encode())
    lines = raw.splitlines()
    check(len(texts) == len(lines), "line count changed")
    return [json.loads(line) for line in lines]


def evaluate(path):
    text = path.read_text()
    rows, _ = ud.dataset(text)
    groups = ud.ud_groups(text, rows)
    panel = [(r, g) for r, g in zip(rows, groups, strict=True) if r.spans is not None]
    check(panel, "no aligned Hebrew sentences")
    totals = [Counter(), Counter()]
    effects, changes = Counter(), Counter()
    for start in range(0, len(panel), 128):
        batch = panel[start:start+128]
        texts = [row.text for row, _ in batch]
        extra = ["--clitic-model", CLITICS]
        docs = predict(texts, "json", *extra)
        before = predict(texts, "components")
        after = predict(texts, "components", *extra, "--learned-splits")
        for (row, group), doc, native, learned in zip(batch, docs, before, after, strict=True):
            compare(doc, native, learned, changes)
            gold, masked = set(), []
            for (a, b), pieces in zip(row.spans, group, strict=True):
                if not pieces:
                    masked.append((a, b))
                else:
                    gold.update((x, y, tag) for (x, y), tag in ud.wiki.component_offsets(a, pieces).items())
            spans = []
            for arm, total in zip((native, learned), totals, strict=True):
                pred = partition(row.text, arm)
                total.update(ud.score(gold, masked, pred))
                spans.append({(a, b) for a, b, _ in pred})
            target = {(a, b) for a, b, _ in gold}
            effects["recovered"] += len(target & (spans[1] - spans[0]))
            effects["lost"] += len(target & (spans[0] - spans[1]))
    check(effects["recovered"] - effects["lost"] ==
          totals[1]["boundaries"] - totals[0]["boundaries"], "boundary balance")
    return dict(sentences=len(panel), unaligned=len(rows)-len(panel), reference=digest(path),
                baseline=ud.measurements(totals[0]), learned=ud.measurements(totals[1]),
                decisions=changes, boundaries=effects)


if __name__ == "__main__":
    pins = read(ud.SOURCES)["he_htb"]["splits"]["test"]
    ud.read_pinned(Path("data"), pins)
    htb = Path("out/clitics/he_htb-screened.conllu")
    with htb.open("wb") as stream:
        subprocess.run(["build/crispnlp-prepare", "exclude", "he", "conllu",
                        "data/he_htb-ud-test.conllu", FIT], check=True, stdout=stream)
    check(digest(CLITICS) == Path("validation/clitics/he.clitics.sha256").read_text().split()[0],
          "Hebrew clitic model changed")
    result = dict(runtime=digest(Path("src/document.cpp")), scorer=digest(Path(__file__)),
                  helpers=digest(Path("scripts/check_learned_splits.py")), model=digest(MODEL),
                  fit=digest(FIT), clitics=digest(CLITICS), test=pins)
    for name, path in (("knesset", Path("inputs/he-dev.conllu")),
                       ("wiki", Path("inputs/wiki-dev.conllu")), ("he_htb", htb)):
        result[name] = evaluate(path)
        print(name, result[name]["boundaries"], flush=True)
        Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n")
