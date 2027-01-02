"""Small deterministic tests for fitting and decoding from the three cached score arrays."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main(binary):
    def invoke(*args, text, reject=False):
        result = subprocess.run([binary, *args], input=text, capture_output=True, text=True)
        if reject:
            if result.returncode <= 0:
                raise ValueError(f"expected a clean rejection for {args}")
        elif result.returncode:
            raise ValueError(result.stderr)
        return result.stdout

    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"scores"
        profile = Path(work)/"profile"
        # All three models predict different marks. Only the GRU follows the sample.
        values = np.zeros((4, 3, 15), np.float32)
        values[:, 0, 2] = 4
        values[:, 1, 1] = 4
        values[:, 2, 3] = 4
        values.tofile(path)
        text, fit = "و كتب\n\n", "وَ كَتَبَ\n\n"
        for command in ("fit-stack-cache", "fit-stack-scales-cache", "fit-stack-choice-cache"):
            result = invoke(command, path, text=fit)
            assert result == invoke(command, path, text=fit)
            header, weights, *rest = result.splitlines()
            magic = "crisp-stack-choice-1" if command == "fit-stack-choice-cache" else "crisp-stack-1"
            assert header == magic+" 0 0 1872"
            w = list(map(float, weights.split()))
            assert len(w) == 12 and w[4] > w[3] and w[10] > w[9]
            bias = np.asarray([list(map(float, line.split())) for line in rest[:124]])
            assert np.any(bias) == (command != "fit-stack-scales-cache")
            profile.write_text(result)
            assert invoke("stack-replay", profile, path, text=text) == fit
        bad_placement = result.splitlines()
        bad_placement[126] = "4 "+"0 "*11
        for bad in ("\n".join(bad_placement), result.replace("-1 0 ", "-1 1 ", 1), result.replace("1872", "1873", 1),
                    result.replace(weights, "nan", 1), result.replace(weights, "-1 "+weights, 1),
                    result[:200], result+"unexpected"):
            profile.write_text(bad)
            invoke("stack-replay", profile, path, text=text, reject=True)
        profile.write_text(result)
        invoke("fit-stack-cache", path, text=text, reject=True)
        for data in (values.tobytes()[:-1], values.tobytes()+b"x", (values+np.nan).tobytes()):
            path.write_bytes(data)
            invoke("fit-stack-cache", path, text=fit, reject=True)
            invoke("stack-replay", profile, path, text=text, reject=True)
    print("calibration checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
