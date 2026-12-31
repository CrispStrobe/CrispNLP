"""Store only the per-edition embedding and provenance needed to rebuild a Q8 file."""
import argparse
from hashlib import sha256
from pathlib import Path

import gguf
import numpy as np

MAGIC = b"CEGRU001"


def layout(path):
    reader = gguf.GGUFReader(str(path))
    source = reader.get_field("diacritizer.source_sha256")
    tensor, = [t for t in reader.tensors if t.name == "embed.weight"]
    if source is None or tensor.tensor_type != gguf.GGMLQuantizationType.F32:
        raise ValueError("unexpected GGUF layout")
    value = source.parts[source.data[0]]
    if value.nbytes != 64 or len(bytes.fromhex(value.tobytes().decode("ascii"))) != 32:
        raise ValueError("invalid checkpoint digest")
    if tensor.data.ndim != 2 or tensor.data.shape[1] != 384 or tensor.data.shape[0] > 64:
        raise ValueError("unexpected character embedding")
    offset = value.ctypes.data-reader.data.ctypes.data
    begin, size = int(tensor.data_offset), tensor.data.nbytes
    if not 0 <= offset < offset+64 <= begin < begin+size <= path.stat().st_size:
        raise ValueError("invalid GGUF offsets")
    return offset, begin, size


def materialize(base, patch):
    data = bytearray(base.read_bytes())
    if patch[:8] != MAGIC or patch[8:40] != sha256(data).digest():
        raise ValueError("wrong edition header or base model")
    offset, start, size = layout(base)
    if len(patch) != 104+size or not np.isfinite(np.frombuffer(patch[104:], "<f4")).all():
        raise ValueError("invalid edition embedding")
    data[offset:offset+64] = patch[72:104].hex().encode()
    data[start:start+size] = patch[104:]
    if sha256(data).digest() != patch[40:72]:
        raise ValueError("reconstructed model differs")
    return data


def pack(base, fitted):
    offset, start, size = layout(base)
    if layout(fitted) != (offset, start, size):
        raise ValueError("incompatible model layout")
    data = fitted.read_bytes()
    patch = (MAGIC + sha256(base.read_bytes()).digest() + sha256(data).digest()
             + bytes.fromhex(data[offset:offset+64].decode()) + data[start:start+size])
    if materialize(base, patch) != data:
        raise ValueError("other parameters changed")
    return patch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["pack", "restore"])
    for key in ("base", "input", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = pack(args.base, args.input) if args.command == "pack" else materialize(args.base, args.input.read_bytes())
    with args.output.open("xb") as stream:
        stream.write(result)
