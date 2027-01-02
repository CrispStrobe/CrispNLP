"""Small native fixtures for training counts and leave-one-report-out votes."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main(binary):
    def invoke(*args, text="", reject=False):
        result = subprocess.run([binary, *args], input=text.encode(), capture_output=True)
        if reject:
            if result.returncode <= 0:
                raise ValueError(f"expected a clean rejection for {args}")
        elif result.returncode:
            raise ValueError(result.stderr)
        return result.stdout

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        train, table, support, votes, profile, source = (root/k for k in ("fit", "table", "counts", "votes", "profile", "input"))
        train.write_text("test\tب:2 ت:1 ث:1\n"*3+"test\tب:f ت:0 ج:1\n")
        data = invoke("train-support", train)
        train.write_text("".join(reversed(train.read_text().splitlines(True))))
        assert data == invoke("train-support", train)
        table.write_bytes(data)
        counts = np.frombuffer(invoke("support-scores", table, text="ب ت ث ج\n"), "<f4").reshape(-1, 2, 15)
        assert counts[0, 0, 2] == counts[0, 1, 2] == counts[1, 0, 1] == 3
        assert counts[1, 1, 1] == 6 and not np.any(counts[3])
        for bad in (b"", data[:-3], data+b"x",
                    "crisp-reading-support-1 2\nW ب 1 2\nW ب 1 3\n".encode(),
                    "crisp-reading-support-1 1\nW ب 1 2 1 2\n".encode(),
                    "crisp-reading-support-1 1\nW ب 1 4294967296\n".encode()):
            table.write_bytes(bad)
            invoke("support-scores", table, text="ب\n", reject=True)
        for bad in ("test\tب:12", "test\tب:z", "test\tX:1"):
            train.write_text(bad+"\n")
            invoke("train-support", train, reject=True)
        profile.write_text("crisp-stack-1 0 1 1872\n"+"1 0 0 "*4+"\n"+"0 "*1860+"\ncrisp-edition-1 0 0\n")
        values = np.zeros((3, 3, 15), "<f4")
        values[:, 0, 1:3] = [[4., 3.8], [0., 8.], [1., 0.]]
        values[2, 0, 0] = 4
        values.tofile(source)
        text = "ب ب\nب\n"

        def run(settings, raw=text, evidence="-", reject=False):
            votes.write_text("crisp-votes-1 "+settings+"\n")
            return invoke("vote-replay", votes, evidence, profile, source, text=raw, reject=reject).decode()

        assert run("0 0 0 0 0 0 0 0") == "بَ بُ\nب\n"
        assert run("0 0 0 0 0 0 2 0", "ب ب ب\n") == "بَ بُ ب\n"
        assert run("0 0 0 0 0 0 2 0", "ب\nب ب\n") == "بُ\nبُ ب\n"
        assert run("0 0 0 0 0 0 0 2\nبُ") == "بُ بُ\nب\n"
        assert run("0 0 0 2 0 0 0 0\nبُ") == "بَ بُ\nب\n"
        counts[:3].tofile(support)
        assert run("0 0 0 0 1 0 0 0", "ب ت ث\n", support) == "بُ تُ ث\n"
        for bad in ("1 0 0 0 0 0 0 0", "0 0", "0 0 0 0 0 0 -1 0", "0 0 0 0 0 0 5 0", "0 0 0 0 0 0 1 nan", "0 "*9):
            run(bad, reject=True)
        for bad in (b"", counts.tobytes(), (counts[:3]+np.nan).tobytes()):
            support.write_bytes(bad)
            run("1 0 0 0 0 0 0 0", evidence=support, reject=True)
    print("reading support and document votes passed")


if __name__ == "__main__":
    main(sys.argv[1])
