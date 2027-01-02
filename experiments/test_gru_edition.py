"""Check normalized pointed input, excluded positions and lossless edition storage."""
import json
from pathlib import Path
import sys
import tempfile

import torch

from fit_gru_edition import examples, pointed_reports
from gru_edition_pack import materialize, pack
from train_beam_context import digest


def rejected(function, *args):
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def check(runtime, trained, folder, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import LABELS
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"sample"
        path.write_text("وَ قال شَّدَّ\n"+" ".join(["كَتَبَ"]*80)+"\n")
        rows = list(pointed_reports(path))
        data, words = examples(rows)
        if words != 82 or int((data[:, 1] >= 0).sum()) != 243 or int((data[:, 2][data[:, 1] >= 0]).sum()) != 161:
            raise ValueError("unscored word or overlapping windows changed coverage")
        if rows[0][1][-1][1] != [LABELS.index("َّ")]*2:
            raise ValueError("shadda labels differ")
        for value in ("بَُ", "نَ abc", "123", "وَ،"):
            path.write_text(value)
            rejected(list, pointed_reports(path))
        path.write_text("كتب")
        rejected(examples, list(pointed_reports(path)))
    manifest = json.loads((folder/"embeddings.json").read_text())
    base = trained/"gru-q8_0.gguf"
    info = dict(base=digest(base), embeddings=digest(folder/"embeddings.json"), editions={})
    for key in ("fixed", "ilam-al-muwaqqiin"):
        fitted = folder/(key+".gguf")
        if digest(fitted) != manifest["editions"][key]["model"]:
            raise ValueError("wrong GGUF")
        patch = pack(base, fitted)
        if materialize(base, patch) != fitted.read_bytes():
            raise ValueError("different model")
        for bad in (patch[:-1], patch+b"x", patch[:104]+bytes([patch[104]^1])+patch[105:]):
            rejected(materialize, base, bad)
        rejected(materialize, fitted, patch)
        info["editions"][key] = dict(model=digest(fitted), bytes=len(patch))
    out.write_text(json.dumps(info, indent=2)+"\n")
    print("sample, coverage, edition storage and wrong-base checks passed", info["editions"], flush=True)


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
