"""Select one model on development before measuring other panels."""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch

from average_attention import load_model
from standalone import records
from test_attention import export_precision
from test_mixed import verify
from train_attention import Development, export


@torch.no_grad()
def main():
    runtime, data, library, source, target, *folders = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    torch.set_num_threads(2)
    target = Path(target)
    target.mkdir()
    data, source = Path(data), Path(source)
    model = load_model(source)
    dev = Development(list(records(data/"dev.txt")), model.base, "cpu")
    anchor = {k: v.clone() for k, v in model.state_dict().items()}
    report = dict(source=hashlib.sha256(source.read_bytes()).hexdigest(),
                  sources=hashlib.sha256((data/"sources.json").read_bytes()).hexdigest(),
                  parents={}, trials=[dict(name="original", weight=0., exact=dev.score(model)["single"])])
    best = 0
    best_state = None
    for folder in map(Path, folders):
        train = json.loads((folder/"student.json").read_text())
        if train["source"] != report["source"] or train["sources"] != report["sources"]:
            raise ValueError("unmatched student")
        path = folder/"attention-q8_0.gguf"
        verify(path, train["q8_0"]["sha256"])
        name = folder.name
        if name in report["parents"] or name == "original":
            raise ValueError("duplicate or reserved name")
        report["parents"][name] = train["q8_0"]["sha256"]
        student = load_model(path).state_dict()
        for w in (.125, .25, .5, .75, 1.):
            state = {k: torch.lerp(v, student[k], w) for k, v in anchor.items()}
            model.load_state_dict(state, strict=True)
            exact = dev.score(model)["single"]
            report["trials"].append(dict(name=name, weight=w, exact=exact))
            print(name, w, exact, flush=True)
            if exact > report["trials"][best]["exact"]:
                best = len(report["trials"])-1
                best_state = state
    report["selected"] = best
    if 0 < report["trials"][best]["weight"] < 1:
        model.load_state_dict(best_state, strict=True)
        weights = target/"student.pt"
        torch.save(best_state, weights)
        shutil.copyfile(data/"dev.txt", target/"dev.txt")
        for kind in ("f32", "q8_0"):
            path = target/("attention-"+kind+".gguf")
            export(model, path, weights, kind)
            report[kind] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report["precision"] = export_precision(ctypes.CDLL(str(Path(library).resolve())), target, model)
    (target/"student.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
