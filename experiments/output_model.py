"""Export a training probe or apply a fitted output correction to the original GRU."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from fit_gru_edition import load_reader


def parameters(data):
    if len(data) != 4+15*193*4 or data[:4] != b"COH1":
        raise ValueError("invalid output correction")
    values = np.frombuffer(data[4:], "<f4").reshape(15, 193).copy()
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 100:
        raise ValueError("invalid output parameters")
    return values


def export(base, correction, path):
    layer = deepcopy(base)
    delta = torch.from_numpy(parameters(correction))
    layer.head.marks.weight.add_(delta[:, :-1])
    layer.head.marks.bias.add_(delta[:, -1])
    with tempfile.TemporaryDirectory() as work:
        state = Path(work)/"gru.pt"
        torch.save(layer.state_dict(), state)
        layer.export(path, state, "q8_0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "trained", "output"):
        parser.add_argument(key, type=Path)
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--probe", action="store_true")
    option.add_argument("--apply", type=Path, help="fit-output correction for this checkpoint")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output file")
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    torch.set_num_threads(1)
    model = load_reader(args.trained)
    if args.probe:
        model.export(args.output, args.trained/"gru.pt", "q8_0", probe=True)
    else:
        export(model, args.apply.read_bytes(), args.output)
