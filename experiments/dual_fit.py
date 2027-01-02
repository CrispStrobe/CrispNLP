"""Fit an edition's embeddings, then fit the output layer against the resulting Q8."""
import argparse
from hashlib import sha256
import json
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import unicodedata

import torch

from fit_gru_edition import fit, load_reader, pointed_reports
from transfer_data import eligible
from output_model import export, parameters
from train_beam_context import digest
from test_edition import pointed


def shrink(delta, strength):
    if strength not in (.5, 1.):
        raise ValueError("use a half or full correction")
    return b"COH1"+(parameters(delta)*strength).astype("<f4").tobytes()


def build(runtime, executable, trained, sample, recipe, out, *, profile=False, reuse=None, keep_embedding=False):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    binary = str(executable.resolve())
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(recipe.read_text())
    for name in ("gru.pt", "gru-fit.json"):
        if digest(trained/name) != spec["inputs"][name]:
            raise ValueError("wrong GRU training files")
    penalty, strength = spec["selected"]["profile" if profile else "alone"]
    if (type(penalty) is not int or type(strength) not in (int, float)
            or not ((penalty == 0 and strength == 0) or (1 <= penalty <= 1000000 and strength in (.5, 1.)))):
        raise ValueError("invalid output fit settings")
    rows = list(pointed_reports(sample))
    text = unicodedata.normalize("NFC", pointed(rows)).encode()
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        state = folder/"gru.pt"
        adapted = load_reader(trained)
        if reuse is None:
            adapted, _ = fit(adapted, rows, folder)
        else:
            prior = json.loads((reuse/"fit.json").read_text())
            if (prior["inputs"] != spec["inputs"] or prior["sample"] != sha256(text).hexdigest()
                    or digest(reuse/"embedding.pt") != prior["embedding"]):
                raise ValueError("wrong sample or embedding checkpoint")
            shutil.copyfile(reuse/"embedding.pt", state)
            adapted.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
        model = folder/"reader.gguf"
        probe = folder/"training-only.gguf"
        if penalty:
            adapted.export(probe, folder/"gru.pt", "q8_0", probe=True)
            data = subprocess.check_output([binary, "fit-output", str(penalty), probe], input=text)
            delta = shrink(data, strength)
            export(adapted, delta, model)
        else:
            delta = b""
            adapted.export(model, state, "q8_0")
        record = dict(inputs=spec["inputs"], recipe=digest(recipe), reports=len(rows),
                      labels=sum(eligible(row) for _, row in rows), embedding=digest(state),
                      sample=sha256(text).hexdigest(), penalty=penalty, strength=strength,
                      correction=sha256(delta).hexdigest() if penalty else None, model=digest(model))
        if profile:
            data = subprocess.check_output([binary, "fit-solo", model], input=text)
            record["profile"] = sha256(data).hexdigest()
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(model, out/"reader.gguf")
        if keep_embedding:
            shutil.copyfile(state, out/"embedding.pt")
        if profile:
            (out/"edition.solo").write_bytes(data)
        (out/"fit.json").write_text(json.dumps(record, indent=2)+"\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "executable", "trained", "sample", "recipe", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--profile", action="store_true", help="use the recipe selected for a refitted solo profile")
    parser.add_argument("--keep-embedding", action="store_true", help="save the private first-stage checkpoint")
    parser.add_argument("--reuse", type=Path, help="reuse a saved first stage from the same pointed sample")
    build(**vars(parser.parse_args()))
