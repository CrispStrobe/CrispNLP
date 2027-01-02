"""Exercise both confidence decisions with synthetic, tied Q8 scores."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

from train_beam_patterns import Patterns
from train_edit_gate import FEATURES, apply, examples, logistic, policies


def main():
    # Agreement, correct change, unreachable target, harmful change and two wrong readings.
    a = np.array([0, 0, 1, 0, 1])
    b = np.array([0, 1, 2, 1, 0])
    x = np.zeros((5, FEATURES))
    x[1:, 0] = 1.
    x[:, 1] = [0., 2., .3, .01, .1]
    decision = a, b, x
    selected = examples(decision, np.array([0, 1, -1, 0, 2]))
    assert np.array_equal(selected[0], x[[1, 3]]) and selected[1].tolist() == [1., 0.]
    weights = logistic([selected])
    assert np.isfinite(weights).all()
    rules = list(policies(weights))
    assert np.array_equal(apply(decision, rules[0]), b)
    assert apply(decision, rules[1]).tolist() == [0, 1, 2, 0, 1]
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        network, table, scores = [root/name for name in ("marks", "table", "scores")]
        net = Patterns()
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
            net.output.bias[1] = 2.
        net.save(network)
        body = struct.pack("<4sdd", b"CWM1", 1., 1.)+network.read_bytes()
        scores.write_bytes(struct.pack("<15f", 0., 1., 1., *([0.]*12)))
        cmd = [sys.argv[1], "beam-decisions", table, scores]

        def run(blob):
            table.write_bytes(blob)
            return subprocess.run(cmd, input="ب\n", capture_output=True, text=True)

        def header(bias, margin=0.):
            return struct.pack("<4s12d", b"CWG1", bias, margin, *([0.]*10))

        for prefix, expected in ((b"", 1), (header(0), 1), (header(-1), 0), (header(-1, 1), 1)):
            result = run(prefix+body)
            assert result.returncode == 0, result.stderr
            fields = list(map(float, result.stdout.split()))
            assert fields[:3] == [0, 1, expected] and len(fields) == 16
            assert fields[4] == 1 and 1.098 < fields[5] < 1.099
            assert fields[5] == fields[6] and fields[7] == 0 and fields[10] == 1
        for bad in (header(0)[:-1], header(1)+b"CWB1", header(0)*2+body,
                    header(-101)+body, header(float("nan"))+body, header(1, float("inf"))+body):
            assert run(bad).returncode
        scores.write_bytes(struct.pack("<15f", 1., *([0.]*14)))
        assert list(map(float, run(header(-1)+body).stdout.split())) == [0]*16
    print("confidence checks passed")


if __name__ == "__main__":
    main()
