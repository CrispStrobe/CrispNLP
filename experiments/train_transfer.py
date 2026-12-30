"""Matched update budgets for old-only and 50% new Arabic mark supervision."""
import json
from pathlib import Path
import struct
import subprocess
import sys

import torch
from torch.nn import functional as F

from evaluate_recurrent import paired
from standalone import inputs, records
from test_mixed import verify
from train_beam_patterns import Patterns, digest, examples
from transfer_data import SEED


def decode(binary, model, ranker, text):
    return subprocess.check_output([binary, "--word-beam", ranker, model],
                                   input=text, text=True).splitlines()


def run(runtime, binary, data, split, previous, out):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    binary = str(binary.resolve())
    out.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    parent = json.loads((previous/"compact-patterns.json").read_text())
    model, ranker = previous/"model.gguf", previous/"compact.bin"
    verify(model, parent["model"])
    verify(ranker, parent["sha256"])
    verify(data/"sources.json", digest(previous/"sources.json"))
    header = struct.pack("<4sdd", b"CWM1", 1., .5)
    raw = ranker.read_bytes()
    if raw[:20] != header:
        raise ValueError("compact scoring changed")
    params = out/"start.bin"
    params.write_bytes(raw[20:])
    verify(params, parent["patterns"])
    dev = list(records(data/"dev.txt"))
    text = inputs(dev)
    base = decode(binary, model, ranker, text)
    expected = parent["panels"]["dev"]["total"]["standalone"]
    if paired(dev, base, base)["total"]["standalone"] != expected:
        raise ValueError("starting predictions changed")
    x, y, _, _, words = examples(split/"extra.txt")
    old_x, old_y, _, _, _ = examples(data/"fit.txt")
    n = len(y)
    if 2*n > len(old_y):
        raise ValueError("insufficient replay")
    replay, control = torch.randperm(len(old_y))[:2*n].chunk(2)
    result = dict(seed=SEED, split=digest(split/"transfer-data.json"), parent=parent["sha256"],
                  model=parent["model"], words=words, marks=n, per_epoch=2*n,
                  dev_start=expected["exact"], arms={})
    print(result, flush=True)
    for name, add_x, add_y in (("replay", old_x[control], old_y[control]), ("mixed", x, y)):
        xx, yy = torch.cat((old_x[replay], add_x)), torch.cat((old_y[replay], add_y))
        net = Patterns().load(params)
        torch.manual_seed(SEED)
        opt = torch.optim.AdamW(net.parameters(), lr=.001)
        scores = []
        path = out/(name+".bin")
        stage = out/"current.bin"
        for epoch in range(2):
            net.train()
            for batch in torch.randperm(len(yy)).split(4096):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(xx[batch]), yy[batch])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            net.eval().save(stage)
            stage.write_bytes(header+stage.read_bytes())
            predicted = decode(binary, model, stage, text)
            score = paired(dev, base, predicted)["total"]["standalone"]["exact"]
            if not scores or score > max(scores):
                path.write_bytes(stage.read_bytes())
            scores.append(score)
            print(name, epoch+1, score, flush=True)
        result["arms"][name] = dict(exact=scores, epoch=1+scores.index(max(scores)), sha256=digest(path))
    options = dict(parent=result["dev_start"], **{k: max(v["exact"]) for k, v in result["arms"].items()})
    result["selected"] = max(options, key=options.get)
    (out/"transfer-fit.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
