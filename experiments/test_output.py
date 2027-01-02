"""Check the affine correction against a separate loss gradient and malformed inputs."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from output_model import parameters


def test(binary):
    rng = np.random.default_rng(42)
    # The middle word is unpointed. Its entire row must be ignored.
    data = rng.normal(0, .35, (5, 207)).astype("<f4")
    with tempfile.TemporaryDirectory() as work:
        cache = Path(work)/"scores"

        def run(x, penalty="64", text="كَتَبَ و فِ\n", reject=False):
            x.tofile(cache)
            p = subprocess.run([binary, "fit-output-cache", penalty, cache], input=text.encode(), capture_output=True)
            if reject:
                if p.returncode <= 0:
                    raise ValueError("expected clean fit rejection")
                return
            if p.returncode:
                raise ValueError(p.stderr)
            return p.stdout

        fitted = run(data)
        w = parameters(fitted).astype(np.float64)
        ids = [0, 1, 2, 4]
        x = np.column_stack((data[ids, 15:], np.ones(4)))
        logits = data[ids, :15]+x@w.T
        p = np.exp(logits-logits.max(axis=1, keepdims=True))
        err = p/p.sum(axis=1, keepdims=True)
        err[np.arange(4), [1, 1, 1, 3]] -= 1
        gradient = 64*w+err.T@x
        if np.max(np.abs(gradient)) > .001:
            raise ValueError("incorrect gradient at fitted weights")
        data[3] = 90
        if run(data) != fitted:
            raise ValueError("unscored word changed fit")
        for value in ("0", "nan", "-1", "3x", "1000001"):
            run(data, value, reject=True)
        for value in (data[:-1], data.ravel()[:-1], np.tile(data, (2, 1)), data+np.nan):
            run(value, reject=True)
        run(data, text="كتب و ف", reject=True)
        for bad in (fitted[1:], fitted+b"x", b"COH1"+np.full(w.shape, np.nan, "<f4").tobytes()):
            try:
                parameters(bad)
            except ValueError:
                continue
            raise ValueError("malformed correction accepted")
    print("C++ output gradient and input checks passed", flush=True)


if __name__ == "__main__":
    test(sys.argv[1])
