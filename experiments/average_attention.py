"""Average three aligned Q8 checkpoints once and evaluate the resulting single file."""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from adapt_recurrent import initialize
from evaluate_recurrent import PANELS
from standalone import inputs, records
from test_attention import export_precision
from test_mixed import compare_reports, verify
from train_attention import Attention, export


def load_model(path):
    from arabic import IDS, LABELS, Tagger
    blocks = {}
    model = Attention(initialize(path, Tagger, IDS, LABELS, attention=blocks)).eval()
    model.blocks.load_state_dict(blocks, strict=True)
    return model


@torch.no_grad()
def main():
    directory, runtime, library, binary, target, *pairs = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    torch.set_num_threads(2)
    lib = ctypes.CDLL(str(Path(library).resolve()))
    names = ("mixed-pilot", "placement", "conditional")
    paths = {}
    parents = {}
    for name, gguf, metadata in zip(names, pairs[::2], pairs[1::2], strict=True):
        info = json.loads(Path(metadata).read_text())
        if info["joint"] != name or info.get("seed", 291231) != 291231:
            raise ValueError("unexpected training run")
        if parents:
            for field in ("pilot", "source", "counts", "layers", "heads", "placement", "trainable"):
                if info[field] != parents[names[0]][field]:
                    raise ValueError(f"unmatched {field}")
        paths[name] = Path(gguf)
        verify(paths[name], info["q8_0"]["sha256"])
        parents[name] = info
    folder = Path(target)
    folder.mkdir()
    shutil.copyfile(Path(directory)/"dev.txt", folder/"dev.txt")
    model = load_model(paths[names[0]])
    states = [model.state_dict()] + [load_model(paths[k]).state_dict() for k in names[1:]]
    average = {k: torch.stack([state[k] for state in states]).mean(0) for k in states[0]}
    model.load_state_dict(average, strict=True)
    weights = folder/"attention.pt"
    torch.save(average, weights)
    metadata = dict(parents={k: v["q8_0"]["sha256"] for k, v in parents.items()})
    for kind in ("f32", "q8_0"):
        path = folder/("attention-"+kind+".gguf")
        export(model, path, weights, kind)
        metadata[kind] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    metadata["precision"] = export_precision(lib, folder, model)
    print(metadata, flush=True)
    (folder/"attention.json").write_text(json.dumps(metadata, indent=2)+"\n")
    report = dict(cpu={}, average={})
    for panel in ("dev", *PANELS):
        rows = list(records(Path(directory)/(panel+".txt")))
        bare = inputs(rows)

        def run(path):
            cmd = [binary, "--vowel-spelling", "--final-tanwin", "--base", path]
            return subprocess.check_output(cmd, input=bare, text=True).splitlines()

        mixed = run(paths["mixed-pilot"])
        cpu = run(paths["placement"])
        merged = run(folder/"attention-q8_0.gguf")
        for key, before, after in (("cpu", mixed, cpu), ("average", cpu, merged)):
            result = compare_reports(rows, before, after)
            report[key][panel] = result
            print(panel, key, result["total"]["standalone"]["exact"], result["reports"], flush=True)
    (folder/"comparison.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
