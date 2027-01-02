"""Export the fitted selector to a private index and check native scores book by book."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from paired_arabic import panel


def main():
    runtime, calibration, binary = sys.argv[1:4]
    sys.path.insert(0, str(Path(runtime) / "tools/diacritics/train"))
    from arabic import prepare, words
    from eval_arabic import compare
    groups, _ = prepare(Path("arabic-cache"))
    trained = json.loads(Path(calibration).read_text())
    lex = {}
    for role, rows in groups.values():
        if role == "train":
            for row in rows:
                for word, labels in row:
                    if min(labels) >= 0 and max(labels) > 0:
                        counts = lex.setdefault(word, [Counter() for _ in word])
                        for c, value in zip(counts, labels):
                            c[value] += 1
    with open("selector.txt", "w") as out:
        print("crispnlp-vowels-1", *trained["weights"], file=out)
        for word, rows in sorted(lex.items()):
            print(word, *(row[i] for row in rows for i in range(15)), file=out)
    records = list(panel(Path("arabic-cache")))
    text = "".join(plain + "\n" for _, _, plain, _ in records)
    actual = subprocess.check_output([binary, "ichkil.gguf", "pilot.gguf", "selector.txt"], input=text, text=True)
    by_book = {}
    for (book, ref, plain, row), marked in zip(records, actual.splitlines(), strict=True):
        compare(row, words(marked), by_book.setdefault(book, Counter()))
    for book, counts in by_book.items():
        if counts != trained["works"][book]["combined"]:
            raise ValueError((book, counts))
    print("Native score totals reproduced for all four readers.", flush=True)
    if len(sys.argv) == 5:
        reserve = json.loads(Path(sys.argv[4]).read_text())
        if reserve["weights"] != trained["weights"]:
            raise ValueError("weights changed")
        records = list(panel(Path("arabic-cache"), reserve=True))
        if {(b, r) for b, r, *_ in records} & {(b, r) for b, r, *_ in panel(Path("arabic-cache"))}:
            raise ValueError("report reused")
        tagged = "".join(book + "\t" + plain + "\n" for book, _, plain, _ in records)
        output = subprocess.check_output([binary, "ichkil.gguf", "pilot.gguf", "selector.txt", "--by-reader"],
                                         input=tagged, text=True)
        routed = {}
        for (book, _, _, row), marked in zip(records, output.splitlines(), strict=True):
            compare(row, words(marked), routed.setdefault(book, Counter()))
        for book, counts in routed.items():
            name = "combined" if book.startswith("al-kulayni/al-kafi-vol-2-") else "ichkil"
            if counts != reserve["works"][book][name]:
                raise ValueError((book, counts))
        result = dict(reports=len(records), works=routed, total=sum(routed.values(), Counter()))
        print(result["total"])
        Path("routed.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
