"""Small executable checks for whole-word candidates, evidence and malformed files."""
from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile


def main():
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fit, table, scores = [root/name for name in ("fit", "counts", "scores")]
        fit.write_text("pilot\tب:1 كتب:123\n"*3+"hadith\tق:1 كتب:113\n"*4+
                       "related\tب:1 كتب:fff\n"*3)
        table.write_bytes(subprocess.check_output([binary, "beam-counts", fit]))
        row = lambda *marks: struct.pack("<15f", *(float(i in marks) for i in range(15)))
        data = row(1)+row(1)+row(1, 2)+row(3)
        scores.write_bytes(data)
        cmd = [binary, "beam-features", table, scores]

        def reject(args):
            proc = subprocess.run(args, input="ب كتب\n", text=True, capture_output=True)
            assert proc.returncode != 0, args

        def candidates(text):
            raw = subprocess.check_output(cmd, input=text+"\n", text=True)
            blocks = raw.strip().split("\n\n")
            result = {}
            for line in blocks[-1].splitlines():
                tags, *values = line.split()
                assert len(values) == 49
                result[tags] = list(map(float, values))
            return result

        left = candidates("ب كتب")
        right = candidates("ق كتب")
        assert len(left) == 12 and next(iter(left)) == "113" and left["113"] == [0]*49
        # Both readings have general evidence, only one has pilot evidence.
        assert left["123"][6] == 0 and left["123"][8] == 1
        assert left["123"][10] == 1 and right["123"][10] == -1
        scores.write_bytes(row(1)+row(0)+row(1)+row(0))
        assert list(candidates("ب كتب")) == ["010", "020", "030"]
        scores.write_bytes(row(1)+row(0)+row(0)+row(0, 5))
        assert list(candidates("ب بتا")) == ["005"]
        for invalid in (data[:-1], data+b"x", row(1)*3+struct.pack("<15f", *([float("nan")]*15))):
            scores.write_bytes(invalid)
            reject(cmd)
        scores.write_bytes(data)
        valid = table.read_bytes()
        for bad in (b"", valid[:10], valid[:-1], valid+b"x",
                    valid[:8]+struct.pack("<d", float("inf"))+valid[16:],
                    valid[:400]+struct.pack("<I", 20000001)+valid[404:]):
            table.write_bytes(bad)
            reject(cmd)
        # Exercise both count escapes, including the 16-bit in-memory overflow.
        fit.write_text("pilot\tب:1 كتب:123\n"*65536+"pilot\tق:1 كتب:113\n"*255)
        table.write_bytes(subprocess.check_output([binary, "beam-counts", fit]))
        gap = candidates("ب كتب")["123"][5]
        assert abs(gap-(math.log1p(65536)-math.log1p(255))) < 1e-10
        print("word beam checks passed")


if __name__ == "__main__":
    main()
