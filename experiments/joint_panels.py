"""Reproduce the screened panels and reserve four more authors before calibration."""
from collections import Counter
import json
from pathlib import Path
import sys

from paired_arabic import fetch
from standalone_data import INDEX, DIGEST, encode, additional
from test_joint_source import screen
from transfer_data import sample

NEW = ("al-waraqat", "nasb-al-raya", "nayl-al-awtar", "al-siyasa-al-shariyya")


def build(runtime, data, split, source, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import keys
    out.mkdir(exist_ok=True)
    stats, protected = screen(data, split, out, return_keys=True)
    if stats != json.loads((source/"joint-source.json").read_text())["sources"]:
        raise ValueError("the earlier calibration or test split changed")
    inventory = {e["id"].split("/")[1]: e for e in json.loads(fetch(INDEX, DIGEST))}
    fresh = {}
    with (out/"additional.txt").open("w") as stream:
        for name in NEW:
            entry = inventory[name]
            if (entry["source"], entry["licence"]) != ("tashkeela", "GPL-2.0-only"):
                raise ValueError(name)
            counts = Counter()
            rows = list(additional(Path("arabic-cache"), entry))
            for row in sample(rows, protected, 4000, True, counts):
                print(name, encode(row), sep="\t", file=stream)
            for row in rows:
                protected.update(keys(row))
            fresh[name] = dict(counts, revision=entry["revision"], sha256=entry["sha256"])
            print(name, counts, flush=True)
    (out/"transfer.txt").write_bytes((split/"transfer.txt").read_bytes())
    (out/"joint-panels.json").write_text(json.dumps(fresh, indent=2)+"\n")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
