"""Small, offline checks for the native Arabic context model and corpus format."""
import subprocess
import sys
import tempfile
from pathlib import Path
from standalone_data import encode, decode


def main():
    binary = sys.argv[1]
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
    print("Standalone dictionary checks passed.")


if __name__ == "__main__":
    main()
