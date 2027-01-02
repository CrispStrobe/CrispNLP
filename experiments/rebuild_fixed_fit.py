"""Rebuild the selected fixed single Q8 from its two calibration works only."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import torch

from dual_fit import shrink
from fit_gru_edition import load_reader
from output_model import export
from standalone import records
from test_edition import pointed
from train_beam_context import digest
from transfer_data import eligible


def rebuild(runtime, executable, source, trained, reference, out):
    if out.exists():
        raise FileExistsError(out)
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(1)
    report = json.loads((reference/"dual/fixed-fit.json").read_text())
    parent = reference/"embeddings/embeddings.json"
    if digest(parent) != report["embeddings"]:
        raise ValueError("unmatched embedding manifest")
    meta = json.loads(parent.read_text())
    for path, key in [(trained/"gru.pt", "checkpoint"), (trained/"gru-fit.json", "fit"),
                      (source/"joint-cache.json", "cache")]:
        if digest(path) != meta[key]:
            raise ValueError("changed training input "+path.name)
    sample = source/"calibration.txt"
    panels = json.loads((source/"joint-cache.json").read_text())["panels"]
    if digest(sample) != panels["calibration"]["labels"]:
        raise ValueError("wrong calibration reports")
    rows = list(records(sample))
    if ({key for key, _ in rows} != report["selection"].keys() or
            sum(eligible(row) for _, row in rows) != report["labels"]):
        raise ValueError("wrong calibration works")
    index = report["winner"]
    embedded, penalty, fraction = report["options"][index]
    if embedded or not penalty or index != report["selected"]["output"]:
        raise ValueError("expected the output-only winner")
    target = report["models"]["output"]
    base = load_reader(trained)
    with tempfile.TemporaryDirectory() as work:
        probe, model = (Path(work)/name for name in ("probe.gguf", "reader.gguf"))
        base.export(probe, trained/"gru.pt", "q8_0", probe=True)
        text = unicodedata.normalize("NFC", pointed(rows))
        raw = subprocess.check_output([executable.resolve(), "fit-output", str(penalty), probe], input=text.encode())
        delta = shrink(raw, fraction)
        if sha256(delta).hexdigest() != target["correction"]:
            raise ValueError("native output correction differs")
        export(base, delta, model)
        if digest(model) != target["sha256"] or model.stat().st_size != target["bytes"]:
            raise ValueError("export differs from scored GGUF")
        with out.open("xb") as stream:
            stream.write(model.read_bytes())
    print(json.dumps(dict(**target, reports=len(rows), labels=report["labels"], sample=digest(sample),
                          recipe=digest(reference/"dual/fixed-fit.json")), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "executable", "source", "trained", "reference", "out"):
        parser.add_argument(key, type=Path)
    rebuild(**vars(parser.parse_args()))
