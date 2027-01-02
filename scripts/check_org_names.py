"""Measure built-in ORG evidence alone, holding person and location recognition fixed."""
from pathlib import Path
import json
import sys

from check_names import MODEL, check, digest, read, ud
from check_pud_tags import compare, component_rows, written_rows
from check_surface_names import references


def main(output):
    prior = read(Path("validation/pud-tags/standalone.json"))
    names = read(Path("validation/names/names.json"))
    check(prior["gguf"] == digest(MODEL) == names["model"], "wrong Arabic Q8")
    report = dict(gguf=prior["gguf"], scorer=digest(Path(__file__)), runtime=digest(Path("src/document.cpp")),
                  comparison=digest(Path("scripts/check_pud_tags.py")))
    for k in ("ar_pud", "padt", "iahlt"):
        rows, _ = references(k)
        panels = [(k+"_written", list(written_rows(rows)), True)]
        if k != "iahlt":
            text = ud.read_pinned(Path("data"), names[k]["reference"])[".conllu"]
            panels.append((k, component_rows(text), False))
        for key, panel, written in panels:
            for pud, arm in [(False, "baseline"), (True, "selected")]:
                extra = ["--pud-tags"] if pud else []
                label = key+("_pud_tags" if pud else "")
                report[label] = compare(panel, prior[key][arm], ["--resolve-names", *extra], written,
                                        alternative=["--resolve-names=per-loc-org", *extra],
                                        allowed={"X>PROPN", "NOUN>DET"} if pud else {"X>PROPN"})
                print(label, report[label]["effects"], flush=True)
                output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
