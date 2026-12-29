"""Check exported contextual scores, the C++ wrapper, and direct Q8 decoding."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn

from evaluate_recurrent import PANELS
from standalone import inputs, records
from test_mixed import compare_reports, verify
from train_context_rank import CLASSES, LETTERS, HIDDEN, RADIUS, contextual, observations, probe, render


def native_delta(driver, weights, rows, scores):
    from arabic import IDS
    payload = bytearray()
    start = 0
    for row in rows:
        ids = np.array([IDS[c] for c in " ".join(w for w, _ in row)], dtype=np.int32)
        count = int((ids > 1).sum())
        values = np.zeros((len(ids), CLASSES), dtype=np.float32)
        values[ids > 1] = scores[start:start+count]
        start += count
        payload.extend(np.int32(len(ids)).tobytes()+ids.tobytes()+values.tobytes())
    if start != len(scores):
        raise ValueError("unaligned probe scores")
    raw = subprocess.check_output([driver, weights], input=payload)
    return np.frombuffer(raw, dtype=np.float32).reshape(scores.shape)


def smoke(binary, wrapper, model, weights):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"invalid"
        for content in ("", "crisp-context-rank-1 0 2", "crisp-context-rank-1 1 1\nnan",
                        weights.read_text()+" 0"):
            path.write_text(content)
            result = subprocess.run([binary, "--context-rank", path, model], input=b"", capture_output=True)
            if not result.returncode or b"context rank" not in result.stderr:
                raise ValueError("invalid rank file accepted")
    text = "\nب\nقالوا شيئا\n"+" ".join(["كان"]*132)+"\n"
    command = ["--context-rank", weights, model]
    direct = subprocess.check_output([binary, *command], input=text, text=True)
    wrapped = subprocess.check_output(["bash", wrapper, *command], input=text, text=True,
                                      env=dict(os.environ, CRISPNLP_TASHKEEL=binary))
    if direct != wrapped:
        raise ValueError("wrapper mismatch")


@torch.no_grad()
def main():
    runtime, root, model, folder, binary, driver, wrapper, baseline, *cache = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    root, folder = Path(root), Path(folder)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    info = json.loads((folder/"context.json").read_text())
    verify(Path(model), info["model"])
    prior = json.loads(Path(baseline).read_text())
    if prior["candidate"] != info["model"]:
        raise ValueError("unexpected baseline")
    for name in ("selected", "joint"):
        verify(folder/(name+".txt"), info["files"][name]["sha256"])
    smoke(binary, wrapper, model, folder/"selected.txt")
    net = nn.Sequential(nn.Linear((2*RADIUS+1)*(LETTERS+CLASSES), HIDDEN), nn.ReLU(),
                        nn.Linear(HIDDEN, CLASSES))
    net.load_state_dict(torch.load(folder/"context.pt", map_location="cpu", weights_only=True))
    net.eval()
    best = info["best"]
    options = dict(selected=(best["choice"], best["placement"]), joint=(.5, .5),
                   choice=(.5, 0.), placement=(0., .5))
    result = dict(model=info["model"], files=info["files"], panels={})
    for panel in ("dev", *PANELS):
        data = list(records(root/(panel+".txt")))
        rows = [r for _, r in data]
        scores = (np.fromfile(Path(cache[0])/(panel+".bin"), dtype=np.float32).reshape(-1, CLASSES)
                  if cache else probe(binary, model, data))
        batch = observations(rows, scores, "cpu")
        delta = contextual(net, batch, torch.arange(len(scores))).numpy()
        actual = native_delta(driver, folder/"selected.txt", rows, scores)
        diff = np.abs(actual-delta)
        if not diff.max() < .0001:
            raise ValueError(f"export mismatch {diff.max()}")
        report = dict(letters=len(scores), max_abs=float(diff.max()), mean_abs=float(diff.mean()))
        _, before = render(rows, scores, delta, 0., 0.)
        bare = inputs(data)
        for name, strength in options.items():
            exact, predicted = render(rows, scores, delta, *strength)
            if name in ("selected", "joint"):
                cmd = [binary, "--context-rank", folder/(name+".txt"), model]
                live = subprocess.check_output(cmd, text=True, input=bare).splitlines()
                if live != predicted:
                    raise ValueError(f"{panel} {name} decoded text differs")
            pair = compare_reports(data, before, predicted)
            for book, work in pair["works"].items():
                if work["previous"] != prior["panels"][panel]["works"][book]["standalone"]:
                    raise ValueError("baseline changed")
            if exact != pair["total"]["standalone"]["exact"]:
                raise ValueError("incorrect word scoring")
            report[name] = pair
            print(panel, name, exact, pair["reports"], flush=True)
        result["panels"][panel] = report
    (folder/"native.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
