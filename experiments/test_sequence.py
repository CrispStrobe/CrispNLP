"""Verify CJS1 and CJS2 predictions, including padding and multiple context blocks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from pack_joint import package
from test_joint_letters import compare
from train_joint_letters import Joint, digest
from train_sequence import Sequence, batch, blocks, lexical, prepare, spelling


def load(path):
    model = Sequence()
    with path.open("rb") as stream, torch.no_grad():
        assert stream.read(4) == b"CJS1"
        stream.read(8)
        for p in model.parameters():
            p.copy_(torch.from_numpy(np.fromfile(stream, "<f4", count=p.numel()).reshape(p.shape)))
        assert not stream.read()
    return model.eval()


@torch.no_grad()
def reference(model, text):
    scores = []
    for line in text.splitlines():
        for width, words in blocks(line.split()):
            x = torch.full((1, width, 12), -1, dtype=torch.int32)
            letters, owner = [], []
            for i, word in enumerate(words):
                x[0, i] = torch.tensor(lexical(word, "t"))
                letters.extend(spelling(word))
                owner.extend([i]*len(word))
            scores.append(model(x, torch.tensor(letters), torch.tensor(owner)).numpy())
    return np.concatenate(scores)


def probe(binary, path, text, expected):
    raw = subprocess.check_output([binary, "joint-scores", path], input=text.encode())
    native = np.frombuffer(raw, "<f4").reshape(-1, 15)
    if native.shape != expected.shape:
        raise ValueError("sequence length mismatch")
    delta = float(np.max(np.abs(native-expected)))
    if not delta < .0005:
        raise ValueError(f"{path.name} native score delta {delta}")
    return native, dict(letters=len(native), max_error=delta)


def main(binary):
    torch.manual_seed(311201)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        fit = root/"fit"
        fit.write_text("test\tب:1 كتب:103 من:00\ntest\tق:f كتب:203\n")
        groups, labels, counts = prepare([fit])
        args, gold, last = batch(groups[8], labels, torch.tensor([1, 0]))
        assert counts == {"test": 3} and gold.tolist() == [2, 0, 3, 1, 1, 0, 3]
        assert last.tolist() == [0, 0, 1, 1, 0, 0, 1] and args[-1].tolist() == [1, 1, 1, 8, 9, 9, 9]
        seq = Sequence()
        torch.nn.functional.cross_entropy(seq(*args), gold).backward()
        assert all(torch.isfinite(p.grad).all() for p in seq.parameters())
        path = root/"sequence.bin"
        seq.export(path)
        model = load(path)
        assert torch.equal(model(*args), seq.eval()(*args))
        text = "ب\n\nو من كتب في الكتاب وللمؤمنين\nإلى السماء\n"+("كتب محمد في بيت " * 16)+"فذكر\n"
        expected = reference(model, text)
        native, _ = probe(binary, path, text, expected)
        # A word outside the previous two-neighbor window must affect both
        # directions, but context must reset between words 64 and 65.
        tokens = ["و"]*65
        lines = [" ".join(tokens)]
        tokens[60] = "ف"
        lines.append(" ".join(tokens))
        context_text = "\n".join(lines)+"\n"
        predictions, _ = probe(binary, path, context_text, reference(model, context_text))
        before, after = np.split(predictions, 2)
        assert not np.array_equal(before[57], after[57])
        assert not np.array_equal(before[63], after[63])
        np.testing.assert_array_equal(before[64], after[64])
        files = [root/"first.bin", root/"second.bin"]
        nets = [Joint().eval(), Joint().eval()]
        for net, file in zip(nets, files):
            net.save(file)
        for f in [path, *files]:
            f.with_name(f.stem+"-fit.json").write_text(json.dumps(dict(bytes=f.stat().st_size, sha256=digest(f))))
        pair = root/"pair.bin"
        pair.write_bytes(package(*files))
        prior, _ = compare(binary, pair, lambda x: (nets[0](x)+nets[1](x))/2, text, "t")
        combined = root/"combined.bin"
        blob = package(*files, sequence=path)
        combined.write_bytes(blob)
        probe(binary, combined, text, (native+prior)/2)
        for bad in (blob[:-1], blob+b"x", b"CJS1"+blob[4:], b"CJS2"+path.read_bytes()[4:],
                    b"CJS1"+blob[4:12]+b"\x00\x00\xc0\x7f"+path.read_bytes()[16:]):
            combined.write_bytes(bad)
            result = subprocess.run([binary, "joint-scores", combined], input=b"", capture_output=True)
            assert result.returncode > 0
    print("sequence checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
