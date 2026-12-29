"""Small, offline checks for the native Arabic context model and corpus format."""
import subprocess
import sys
import tempfile
from pathlib import Path
from standalone_data import encode, decode, novel_spans


def main():
    binary = sys.argv[1]
    row = [(str(i), [1]) for i in range(40)]
    protected = {" ".join(str(i) for i in range(a, a+8)) for a in (8, 10, 22)}
    assert list(novel_spans(row, protected)) == [row[:8], row[30:]]
    assert list(novel_spans(row[:8], {" ".join(str(i) for i in range(8))})) == []
    with_hamza = [("أ", [1])]*8 + row[:8]
    assert list(novel_spans(with_hamza, {" ".join(["ا"]*8)})) == [row[:8]]
    row = [("قال", [1, 0, 1]), ("علي", [1, 3, 10]), ("لم", [0, -100])]
    assert decode(encode(row)) == row
    with tempfile.TemporaryDirectory() as work:
        train = Path(work) / "fit.txt"
        train.write_text("pilot\t" + encode(row) + "\nhadith\t" + encode(row) + "\n")
        cmd = [binary, "train", train]
        output = subprocess.check_output(cmd, text=True)
        assert subprocess.check_output(cmd, text=True) == output
        header, *body = output.splitlines()
        assert header == f"crisp-tashkeel-context-1 {len(body)}"
        entries = {k: v for k, v in (line.split(" ", 1) for line in body)}
        assert entries["Wقال"] == "3 1 2 -1 0 2 -1 1 2 -1"
        assert entries["Dعلي"] == "3 1 1 -1 3 1 -1 10 1 -1"
        assert entries["Lقال.علي"] == entries["Wعلي"]
        assert "Wلم" not in entries
        for invalid in ("fresh\tقال:101", "pilot\tقال:10", "pilot\tقال:ggg"):
            train.write_text(invalid)
            assert subprocess.run(cmd, capture_output=True).returncode
        bad = Path(work) / "placement.txt"
        header = "crisp-placement-1 0\n1\n"
        leaf = "-1 0\n"
        for payload in ("", "crisp-placement-1 0\n129", header+"9 2\n"+leaf*2+"1\n"+leaf,
                        header+"0 0\n"*7+leaf*8+"1\n"+leaf, header+leaf+"1\n16 2\n"+leaf*2,
                        header+leaf+"1\n"+leaf+"trailing", header+leaf+"1\n-1 nan", header+leaf):
            bad.write_text(payload)
            proc = subprocess.run([binary, "--placement", bad, "--compact", "x", "y"], capture_output=True)
            assert proc.returncode and b"placement" in proc.stderr, proc.stderr
        bad = Path(work) / "edition.profile"
        rule = "Wقال:101 102\n"
        for payload in ("", "crisp-edition-1 0 100001", "crisp-edition-1 2 0",
                        "crisp-edition-1 0 1\nWقال:101 ff1", "crisp-edition-1 1 1\nL^ق$:0 12",
                        "crisp-edition-1 0 1\nIقال:101 100", "crisp-edition-1 0 1\n"+rule+"stuff",
                        "crisp-edition-1 1 2\n"+rule*2):
            bad.write_text(payload)
            proc = subprocess.run([binary, "--edition", bad, "placement", "x", "y"], capture_output=True)
            assert proc.returncode and b"edition" in proc.stderr, proc.stderr
        bad = Path(work) / "vowels.txt"
        header = "crisp-vowels-1\n"
        for payload in ("", "other", header+"0 "*53, header+"0 "*55, header+"0 "*53+"nan",
                        header+"0 "*53+"999"):
            bad.write_text(payload)
            proc = subprocess.run([binary, "--rescore", bad, "table", "x", "y"], capture_output=True)
            assert proc.returncode and b"vowel" in proc.stderr, proc.stderr
    print("Standalone dictionary, placement and edition checks passed.")


if __name__ == "__main__":
    main()
