"""Small CPU transfer, GGUF export and native inference checks."""
import argparse
import ctypes
from pathlib import Path
import sys
import tempfile

import torch

from adapt_recurrent import initialize
from probe_recurrent import native, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger, write, tensors
    torch.set_num_threads(2)
    torch.manual_seed(29)
    lib = ctypes.CDLL(str(args.library.resolve()))
    row = [("قال", [1, 0, 1]), ("محمد", [2, 1, 4, 1]), ("لم", [-100, -100])]
    ids, labels, final = tensors([row*17, row], "cpu")
    with tempfile.TemporaryDirectory() as work, torch.no_grad():
        root = Path(work)
        network = Tagger(len(IDS)+1, 32, [len(LABELS)], 0.)
        weights = root/"dummy.pt"
        torch.save(network.state_dict(), weights)
        for dtype in ("f32", "q8_0"):
            path = root/(dtype+".gguf")
            write(network, str(path), weights, dtype)
            imported = initialize(path, Tagger, IDS, LABELS).eval()
            prediction = imported(ids)[0].numpy()
            if dtype == "f32":
                torch.testing.assert_close(imported(ids)[0], network(ids)[0])
            compiled = native(lib, path, ids.numpy(), len(LABELS))
            diff = compare(prediction, compiled, labels.numpy(), final.numpy())
            print(dtype, diff)
            assert diff["words"] == 36 and diff["letters"] == 126
            # The native Q8 multiplication can quantize the activations too.
            assert diff["max_abs"] < (.0001 if dtype == "f32" else .05)
        changed = prediction.copy()
        changed[0, 0, 3] = 100
        assert compare(prediction, changed, labels.numpy(), final.numpy())["max_abs"] > 90
    print("Recurrent import and native scores passed.")


if __name__ == "__main__":
    main()
