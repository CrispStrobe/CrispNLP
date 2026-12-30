"""Check context serialization, boundary words, lexical support and native score differences."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import torch

from evaluate_beam_context import combine
from train_beam_context import Context, context, examples, inventory, reading


def main():
    binary = sys.argv[1]
    torch.manual_seed(301201)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        fit, table, params, scores = [root/name for name in ("fit", "table", "model", "scores")]
        fit.write_text("pilot\tب:1 كتب:123\n"*3+"hadith\tق:1 كتب:113\n"*4+
                       "related\tب:1 كتب:133\n"*2+"pilot\tكتب:103 كتب:fff\n"*5)
        scored, choices, labels, prior = inventory(fit)
        x, g, y, related = examples(fit, choices)
        assert scored == 23 and len(choices) == 1 and len(y) == 7 and int(related.sum()) == 3
        assert y.tolist() == [1]*3+[0]*4 and not g.any()
        assert prior[0, 0] > prior[0, 1] > prior[0, 2]
        assert labels[0, 0].tolist() == reading("كتب", "113")
        original = subprocess.check_output([binary, "beam-counts", fit])
        net = Context().eval()
        net.save(params)
        loaded = Context().load(params)
        assert torch.equal(net(x, labels[g]), loaded(x, labels[g]))
        raw = combine(original, b"", 1., params.read_bytes())
        table.write_bytes(raw)
        command = [binary, "beam-features", table, scores]
        for words in (["كتب"], ["ب", "كتب"], ["كتب", "ق"], ["ب", "ق", "كتب", "ق", "ب"]):
            sequence = "".join("113" if word == "كتب" else "1" for word in words)
            scores.write_bytes(b"".join(struct.pack("<15f", *(float(j == int(t)) for j in range(15)))
                                        for t in sequence))
            text = " ".join(words)+"\n"
            blocks = subprocess.check_output(command, input=text, text=True).strip().split("\n\n")
            i = words.index("كتب")
            diffs = {s.split()[0]: float(s.split()[-1]) for s in blocks[i].splitlines()}
            padded = ["^", "^"]+words+["$", "$"]
            keys = sum((context(padded[i+d]) for d in (0, 1, 3, 4)), [])
            alternatives = torch.tensor([[reading("كتب", t) for t in ("113", "123")]])
            a, b = net(torch.tensor([keys]), alternatives).detach()[0].tolist()
            assert abs(diffs["123"]-(b-a)) < 1e-5 and diffs["123"] != 0
            assert diffs["113"] == diffs["133"] == 0
        for bad in (raw[:-1], raw+b"x", raw[:-4]+struct.pack("<f", float("nan")),
                    combine(original, b"", float("nan"), params.read_bytes()),
                    combine(original, b"", -1., params.read_bytes()),
                    combine(original, b"", 1., b"bad!")):
            table.write_bytes(bad)
            assert subprocess.run(command, input=text, text=True, capture_output=True).returncode
    print("context model checks passed")


if __name__ == "__main__":
    main()
