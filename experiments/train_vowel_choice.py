"""Continue the compact reviser with less weight on bare positions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

from adapt_recurrent import initialize
from paired_arabic import fetch
from train_standalone import examples


@torch.no_grad()
def decode(model, x):
    model.eval()
    return torch.cat([model(piece)[0].argmax(-1) for piece in x.split(256)])


def metrics(pilot, candidate, gold, final):
    # The pilot owns placement. All reference labels are used only for scoring.
    pred = torch.where((pilot > 0) & (candidate > 0), candidate, pilot)
    wrong = (pred != gold) & (gold >= 0)
    end = final.flatten().long()
    ids = end.cumsum(0)-end
    total = int(((gold >= 0) & final).sum())
    return dict(words=total, exact=total-int(ids[wrong.flatten()].unique().numel()),
                internal=total-int(ids[(wrong & ~final).flatten()].unique().numel()),
                ending_errors=int((wrong & final).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("reviser", type=Path)
    parser.add_argument("metadata", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger, tensors, write
    from devotional import EXPECTED
    data = args.data
    pilot = data/"pilot.gguf"
    url = ("https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/"
           "78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf")
    pilot.write_bytes(fetch(url, EXPECTED["pilot"]))
    digest = hashlib.sha256(args.reviser.read_bytes()).hexdigest()
    if digest != json.loads(args.metadata.read_text())["sha256"]:
        raise ValueError("unexpected reviser")
    torch.manual_seed(301229)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, final = tensors(examples(data/"dev.txt", None), device)
    first = decode(initialize(pilot, Tagger, IDS, LABELS).to(device), x)
    net = initialize(args.reviser, Tagger, IDS, LABELS).to(device)
    stats = dict(source=digest, history=[], counts={})
    checkpoint = data/"choice.pt"

    def evaluate(phase, epoch):
        result = dict(phase=phase, epoch=epoch, **metrics(first, decode(net, x), y, final))
        print(result, flush=True)
        if not stats["history"] or result["exact"] > stats["history"][stats["selected"]]["exact"]:
            stats["selected"] = len(stats["history"])
            torch.save(net.state_dict(), checkpoint)
        stats["history"].append(result)

    evaluate("initial", 0)
    for phase, epochs, sources, lr in (("all", 3, None, .0005),
                                       ("adapt", 4, {"pilot", "related"}, .00022)):
        net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
        train = tensors(examples(data/"fit.txt", sources), device)
        stats["counts"][phase] = int(((train[1] >= 0) & train[2]).sum())
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00008)
        for epoch in range(1, epochs+1):
            start = time.monotonic()
            net.train()
            for batch in torch.randperm(len(train[0]), device=device).split(256):
                ids, gold, last = [v[batch] for v in train]
                optimizer.zero_grad(set_to_none=True)
                scores = net(ids)[0]
                loss = F.cross_entropy(scores.transpose(1, 2), gold, reduction="none")
                # Keep some supervision for abstaining so the pilot can still win disagreements.
                weights = (.1*(gold == 0) + (gold > 0)) * (1+.5*last)
                objective = (loss * weights).sum() / weights.sum().clamp_min(1)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
            evaluate(phase, epoch)
            print("seconds", round(time.monotonic()-start, 1), flush=True)
        del train
    net.cpu().load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    output = data/"choice.gguf"
    write(net, str(output), checkpoint, "q8_0")
    stats.update(sha256=hashlib.sha256(output.read_bytes()).hexdigest(), bytes=output.stat().st_size)
    (data/"choice.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
