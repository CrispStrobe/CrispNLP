"""Use the unmodified C++ two-pass decoder with each single-model attention checkpoint."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from evaluate_recurrent import PANELS, paired
from standalone import inputs, records


def main():
    runtime, directory, compact, candidates, binary, target, *names = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    data, root, weights = map(Path, (directory, compact, candidates))
    pilot, original = root/"pilot.gguf", root/"reviser.gguf"
    options = dict(original=original)
    for name in names or ("single", "padded"):
        if name in options or not name.isidentifier():
            raise ValueError("invalid or duplicate model name")
        meta = json.loads((weights/(name+".json")).read_text())
        options[name] = weights/(name+"-q8_0.gguf")
        for path, digest in ((pilot, meta["pilot"]), (original, meta["source"]),
                             (options[name], meta["q8_0"]["sha256"])):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("unexpected network")
    results = {}
    for panel in ("dev", *PANELS):
        rows = list(records(data/(panel+".txt")))
        bare = inputs(rows)
        first = subprocess.check_output([binary, "--base", pilot], input=bare, text=True)

        def revise(path):
            cmd = [binary, "--vowel-spelling", "--revise", path]
            return subprocess.check_output(cmd, input=first, text=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            decoded = dict(zip(options, pool.map(revise, options.values()), strict=True))
        before = decoded.pop("original").splitlines()
        for name, result in decoded.items():
            if panel == "fresh":
                args = [binary, "--vowel-spelling", "--compact", pilot, options[name]]
                if result != subprocess.check_output(args, input=bare, text=True):
                    raise ValueError("native compact output changed")
            summary = paired(rows, before, result.splitlines())
            results.setdefault(name, {})[panel] = summary
            print(name, panel, summary["total"]["standalone"]["exact"], flush=True)
    Path(target).write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
