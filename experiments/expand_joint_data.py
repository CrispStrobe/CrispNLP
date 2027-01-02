"""Recover uncapped training spans only after protecting the ten Tashkeela study works."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from paired_arabic import fetch
from standalone_data import additional, decode, encode, INDEX, DIGEST
from transfer_data import sample, TEST, TRAIN

CALIBRATION = ("akhlaq-hamalat-al-quran", "kashf-al-asrar")
EARLIER = ("al-turuq-al-hukmiyya", "ahkam-al-quran")
ADDITIONAL = ("al-waraqat", "nasb-al-raya", "nayl-al-awtar", "al-siyasa-al-shariyya")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(runtime, data, split, cache_info, directory):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import prepare, keys
    cache = Path("arabic-cache")
    directory.mkdir(exist_ok=True, parents=True)
    index = json.loads(fetch(INDEX, DIGEST))
    control, = [e for e in index if e["id"].split("/")[1] == "tahdhib-al-ahkam-vol-5"]
    inventory = {e["id"].split("/")[1]: e for e in index
                 if e["source"] == "tashkeela" and e["licence"] == "GPL-2.0-only"}
    groups, _ = prepare(cache)
    protected = {k for _, rows in groups.values() for row in rows for k in keys(row)}
    for row in additional(cache, control):
        protected.update(keys(row))
    for panel in ("fit", "dev", "initial", "reserve", "fresh"):
        with (data/(panel+".txt")).open() as stream:
            for line in stream:
                protected.update(keys(decode(line.split("\t")[1])))
    stats = dict(registry=DIGEST, sources=digest(data/"sources.json"), works={})
    # The earlier study screened both earlier works before sampling calibration.
    for role, names in (("protected", TEST+EARLIER), ("calibration", CALIBRATION),
                        ("excluded", ADDITIONAL), ("training", TRAIN)):
        # Reproduce the original calibration exclusions, including the capped
        # training sample, without removing that training text from the new fit.
        active = protected
        if role == "calibration":
            active = protected.copy()
            with (split/"extra.txt").open() as old:
                for line in old:
                    active.update(keys(decode(line.split("\t")[1])))
        with (directory/(role+".txt")).open("w") as stream:
            for name in names:
                entry = inventory[name]
                rows = list(additional(cache, entry))
                counts = Counter()
                if role in ("calibration", "training"):
                    limit = 4000 if role == "calibration" else sys.maxsize
                    for row in sample(rows, active, limit, role == "calibration", counts):
                        print(name, encode(row), sep="\t", file=stream)
                if role != "training":
                    for row in rows:
                        protected.update(keys(row))
                        if role == "calibration":
                            active.update(keys(row))
                stats["works"][name] = dict(counts, role=role, revision=entry["revision"],
                                             sha256=entry["sha256"])
                print(name, counts, flush=True)
                del rows
    stats["calibration"] = digest(directory/"calibration.txt")
    if json.loads(cache_info.read_text())["panels"]["calibration"]["labels"] != stats["calibration"]:
        raise ValueError("calibration reports differ")
    (directory/"expanded-data.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
