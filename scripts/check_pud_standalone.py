"""Measure PUD tags with the built-in Arabic name resolver, using only the general GGUF."""
from pathlib import Path
import json
import sys

from check_names import MODEL, check, digest, read, ud
from check_pud_tags import compare, component_rows, written_rows
from check_surface_names import references


def main(dest):
    names = read(Path("validation/names/names.json"))
    written = read(Path("validation/surface-names/surface.json"))
    check(digest(MODEL) == names["model"], "wrong Arabic Q8")
    report = dict(gguf=names["model"], scorer=digest(Path(__file__)),
                  comparison=digest(Path("scripts/check_pud_tags.py")), runtime=digest(Path("src/document.cpp")))
    flags = ["--resolve-names"]
    for key in ("ar_pud", "padt", "iahlt"):
        if key in ("ar_pud", "padt"):
            text = ud.read_pinned(Path("data"), names[key]["reference"])[".conllu"]
            report[key] = compare(component_rows(text), names[key]["resolved"], flags)
        rows, _ = references(key)
        report[key+"_written"] = compare(list(written_rows(rows)), written[key]["resolved"], flags, True)
        dest.write_text(json.dumps(report, indent=2)+"\n")
        print(key, report[key+"_written"]["effects"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
