"""Package trained Arabic networks without any evaluation data."""
import argparse
import hashlib
import json
from pathlib import Path
import struct


def packed(params, placement, choice, source="p"):
    return struct.pack("<4sff", {"p": b"CJL1", "t": b"CJT1"}[source], placement, choice)+params


def packed_pair(mixed, specialist, placement=1., choice=1.):
    return struct.pack("<4sff", b"CJT2", placement, choice)+mixed+specialist


def read_fit(file, magic=b"JLT1"):
    manifest = file.with_name(file.stem+"-fit.json")
    fit = json.loads(manifest.read_text())
    params = file.read_bytes()
    if (len(params) != fit["bytes"] or params[:4] != magic or
            hashlib.sha256(params).hexdigest() != fit["sha256"]):
        raise ValueError(f"{file} does not match the {magic.decode()} training receipt")
    return params


def package(first, second=None, sequence=None):
    primary = read_fit(first)
    if sequence is not None:
        if second is None:
            raise ValueError("the combined model needs both letter networks")
        context = read_fit(sequence, b"CJS1")
        return b"CJS2"+context[4:]+primary+read_fit(second)
    if second is None:
        return packed(primary, 1., 1., "t")
    return packed_pair(primary, read_fit(second))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, nargs="?")
    parser.add_argument("--sequence", type=Path, help="combine both letter networks with a CJS1 model")
    args = parser.parse_args()
    blob = package(args.first, args.second, args.sequence)
    with args.output.open("xb") as stream:
        stream.write(blob)
