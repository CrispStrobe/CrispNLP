"""Measure checkpoint, native F32 and Q8 differences on identical padded development windows."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from train_standalone import examples


def native(lib, path, ids, classes):
    lib.crispembed_diacritizer_open.argtypes = [ct.c_char_p, ct.c_int, ct.c_char_p, ct.c_size_t]
    lib.crispembed_diacritizer_open.restype = ct.c_void_p
    lib.crispembed_diacritizer_close.argtypes = [ct.c_void_p]
    lib.crispembed_diacritizer_close.restype = None
    lib.crispembed_diacritizer_scores.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t,
                                                  ct.c_void_p, ct.c_size_t]
    error = ct.create_string_buffer(512)
    handle = lib.crispembed_diacritizer_open(bytes(path), 1, error, len(error))
    if not handle:
        raise ValueError(error.value)
    try:
        x = np.ascontiguousarray(ids, dtype=np.int32)
        out = np.empty((*x.shape, classes), np.float32)
        for row, scores in zip(x, out, strict=True):
            if lib.crispembed_diacritizer_scores(handle, row.ctypes.data, row.size,
                                                scores.ctypes.data, scores.size):
                raise ValueError("native scoring failed")
        return out
    finally:
        lib.crispembed_diacritizer_close(handle)


def compare(before, after, labels, final):
    valid = labels >= 0
    index = np.cumsum(final) - final.ravel()
    total = int((valid & final).sum())

    def correct(prediction):
        hit = np.ones(total, bool)
        # Word IDs include unscored context, so compress to the scored IDs.
        scored = index[(valid & final).ravel()]
        missed = index[((prediction != labels) & valid).ravel()]
        hit[np.searchsorted(scored, missed)] = False
        return hit

    a, b = before.argmax(-1), after.argmax(-1)
    first, second = correct(a), correct(b)
    delta = np.abs(before[valid]-after[valid])
    if not np.isfinite(delta).all():
        raise ValueError("invalid logit")
    return dict(max_abs=float(delta.max()), mean_abs=float(delta.mean()), letters=int(valid.sum()),
                changed=int(((a != b) & valid).sum()), words=total, before=int(first.sum()),
                after=int(second.sum()), gained=int((second & ~first).sum()), lost=int((first & ~second).sum()))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("library", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger, tensors, write
    root = args.data
    lib = ct.CDLL(str(args.library.resolve()))
    torch.set_num_threads(2)
    x, gold, final = tensors(examples(root/"dev.txt", None), "cpu")
    counts = {}
    for name, metadata, artifact in (("standalone", "neural", "standalone-q8_0"), ("adapted", "adapted", "adapted")):
        stats = json.loads((root/(metadata+".json")).read_text())
        net = Tagger(len(IDS)+1, stats["width"], [len(LABELS)], 0.)
        weights = root/(name+".pt")
        net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        net.eval()
        ref = torch.cat([net(piece)[0] for piece in x.split(64)]).numpy()
        with tempfile.TemporaryDirectory() as work:
            full = Path(work)/"fp32.gguf"
            write(net, str(full), weights, "f32")
            fp = native(lib, full, x.numpy(), len(LABELS))
        q8 = native(lib, root/(artifact+".gguf"), x.numpy(), len(LABELS))
        counts[name] = dict(windows=len(x), export=compare(ref, fp, gold.numpy(), final.numpy()),
                            quantization=compare(fp, q8, gold.numpy(), final.numpy()))
        print(name, counts[name], flush=True)
    (root/"precision.json").write_text(json.dumps(counts, indent=2)+"\n")


if __name__ == "__main__":
    main()
