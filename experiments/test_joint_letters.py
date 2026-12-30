"""Check native scores on bare letters, short words and context boundaries."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

from train_joint_letters import Joint, examples, features


def packed(params, placement, choice, source="p"):
    return struct.pack("<4sff", {"p": b"CJL1", "t": b"CJT1"}[source], placement, choice)+params


def compare(binary, path, net, text, source="p"):
    keys = []
    for line in text.splitlines():
        words = line.split()
        for i in range(len(words)):
            keys.extend(features(words, i, source))
    raw = subprocess.check_output([binary, "joint-scores", path], input=text.encode())
    native = np.frombuffer(raw, "<f4").reshape(-1, 15)
    with torch.no_grad():
        reference = net(torch.tensor(keys, dtype=torch.int32)).numpy()
    if native.shape != reference.shape:
        raise ValueError("joint output shape changed")
    error = float(np.max(np.abs(reference-native)))
    if not error < .0002:
        raise ValueError(f"joint score delta {error}")
    return native, error


def main():
    binary = sys.argv[1]
    torch.set_num_threads(1)
    torch.manual_seed(301231)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        fit, params, model = root/"fit", root/"params", root/"model"
        fit.write_text("pilot\tب:1 كتب:103 من:00\nhadith\tق:f كتب:203\n")
        x, y, group, related, words = examples([fit])
        assert words == 3 and y.tolist() == [1, 1, 0, 3, 2, 0, 3]
        assert group.tolist() == [0, 1, 1, 1, 2, 2, 2] and related.sum() == 4
        assert features(["كتب"], 0, "p") != features(["كتب"], 0, "h")
        net = Joint().eval()
        net.save(params)
        loaded = Joint().load(params)
        assert torch.equal(net(x), loaded(x))
        text = "ب\n\nو من كتب في الكتاب وللمؤمنين\nإلى السماء\n"
        raw = packed(params.read_bytes(), .25, .5)
        model.write_bytes(raw)
        compare(binary, model, loaded, text)
        model.write_bytes(packed(params.read_bytes(), .25, .5, "t"))
        compare(binary, model, loaded, text, "t")
        for bad in (b"BAD!"+raw[4:], raw[:-1], raw+b"x", b"CJL1"+struct.pack("<f", -1)+raw[8:],
                    b"CJL1"+struct.pack("<f", float("nan"))+raw[8:], raw[:12]+b"BPT1"+raw[16:]):
            model.write_bytes(bad)
            result = subprocess.run([binary, "joint-scores", model], input=b"", capture_output=True)
            assert result.returncode > 0
        scores = root/"scores"
        # A ranker-free replay must honor both bare and nonempty winners.
        scores.write_bytes(struct.pack("<15f", 0., 1., *([0.]*13))+struct.pack("<15f", 1., *([0.]*14)))
        assert subprocess.check_output([binary, "beam-replay", scores], text=True, input="بت\n") == "بَت\n"
        for bad in (b"", scores.read_bytes()+b"x"):
            scores.write_bytes(bad)
            assert subprocess.run([binary, "beam-replay", scores], input="بت\n".encode(),
                                  capture_output=True).returncode > 0
    print("joint letter tests passed")


if __name__ == "__main__":
    main()
