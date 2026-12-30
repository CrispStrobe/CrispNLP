"""Benchmark the Q8 model alone, then with the original and smaller context tables."""
import json
from pathlib import Path
import sys

from bench_compact import benchmark


def main():
    directory, binary, previous, target = map(Path, sys.argv[1:])
    model = previous/"model.gguf"
    reader = json.loads((previous/"beam.json").read_text()).get("reader_header")
    base = ["--reader-spelling"] if reader else ["--vowel-spelling", "--final-tanwin", "--base"]
    commands = {
        "base": [*base, model],
        "published": ["--word-beam", previous/"ranker.bin", model],
        "compact": ["--word-beam", target/"compact.bin", model],
    }
    # Keep this process free of torch and numpy so fork does not inflate child RSS.
    reports = (directory/"reserve.txt").read_text().splitlines()[:8]
    data = "".join(" ".join(w.split(":")[0] for w in line.split("\t")[1].split())+"\n"
                   for line in reports).encode()
    output = benchmark(str(binary.resolve()), commands, data)
    (target/"bench.json").write_text(json.dumps(output, indent=2)+"\n")


if __name__ == "__main__":
    main()
