"""Check native letter features on supported and unseen Arabic readings."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import torch

from train_beam_patterns import Patterns, centers, examples, neighbor


def main():
    binary = sys.argv[1]
    torch.manual_seed(301202)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        fit, table, params, scores = [root/name for name in ("fit", "table", "model", "scores")]
        fit.write_text("pilot\tب:1 كتب:113\n"*3+"hadith\tق:1 كتب:123\n"*2+"pilot\tكتب:103 كتب:fff\n")
        x, y, group, domain, n = examples(fit)
        assert n == 11 and len(x) == 22 and int(domain.sum()) == 14
        assert group[-1].item() == 10 and y[-2:].tolist() == [0, 2]
        original = subprocess.check_output([binary, "beam-counts", fit])
        net = Patterns().eval()
        net.save(params)
        loaded = Patterns().load(params)
        assert torch.equal(net(x), loaded(x))
        prefix = struct.pack("<4sdd", b"CWP1", .25, .5)
        raw = prefix+params.read_bytes()+original
        table.write_bytes(raw)
        command = [binary, "beam-features", table, scores]
        for words, i, tags, known in ((["كتب"], 0, "113", True), (["ب", "كتب"], 1, "123", False),
                                      (["ب", "ق"], 0, "1", True), (["ق", "كتب", "ب"], 1, "103", False),
                                      (["وللمؤمنين"], 0, "103112003", False)):
            seq = "".join(tags if j == i else "1" for j in range(len(words)))
            scores.write_bytes(b"".join(struct.pack("<15f", *(float(j == int(t)) for j in range(15)))
                                        for t in seq))
            text = " ".join(words)+"\n"
            blocks = subprocess.check_output(command, input=text, text=True).strip().split("\n\n")
            padded = ["^"]+words+["$"]
            sides = neighbor(padded[i])+neighbor(padded[i+2])
            mask = "".join("0" if c == "0" else "1" for c in tags)
            keys = [k+sides for k in centers(words[i], mask)]
            logits = net(torch.tensor(keys)).detach().tolist()
            lines = blocks[i].splitlines()
            assert len(lines) > 1 and lines[0].split()[0] == tags
            for line in lines:
                fields = line.split()
                assert len(fields) == 52
                pairs = [(int(a, 16)-1, int(b)-1) for a, b in zip(fields[0], tags, strict=True) if b != "0"]
                delta = sum(row[a]-row[b] for (a, b), row in zip(pairs, logits, strict=True))
                actual = list(map(float, fields[-2:]))
                assert abs(actual[known]-delta) < 1e-5 and actual[not known] == 0
            assert float(lines[1].split()[-2+int(known)]) != 0
        compact = b"CWM1"+prefix[4:]+params.read_bytes()
        table.write_bytes(compact)
        blocks = subprocess.check_output(command, input=text, text=True).strip().split("\n\n")
        for line in blocks[i].splitlines():
            fields = line.split()
            assert not any(map(float, fields[6:-2]))
            digits = [(int(a, 16)-1, int(b)-1) for a, b in zip(fields[0], tags, strict=True) if b != "0"]
            deltas = [v[a]-v[b] for v, (a, b) in zip(logits, digits, strict=True)]
            assert abs(float(fields[-2])-sum(deltas[:-1])) < 1e-5
            assert abs(float(fields[-1])-deltas[-1]) < 1e-5
        for bad in (compact[:-1], compact+b"x", raw[:24], raw[:-1], raw+b"x", raw[:20]+b"bad!"+raw[24:],
                    raw[:4]+struct.pack("<d", float("nan"))+raw[12:],
                    raw[:12]+struct.pack("<d", -1.)+raw[20:],
                    raw[:24]+struct.pack("<f", float("inf"))+raw[28:]):
            table.write_bytes(bad)
            assert subprocess.run(command, input=text, text=True, capture_output=True).returncode
    print("shared mark pattern checks passed")


if __name__ == "__main__":
    main()
