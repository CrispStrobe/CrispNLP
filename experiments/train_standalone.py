"""Fit an independent Arabic model in the native CrispEmbed LSTM format."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from standalone import records


def examples(path, groups):
    for source, row in records(path):
        if groups and source not in groups:
            continue
        yield [(w, d if min(d) >= 0 and max(d) > 0 else [-100]*len(w)) for w, d in row]


@torch.no_grad()
def measure(model, data):
    x, y, final = data
    model.eval()
    pred = torch.cat([model(piece)[0].argmax(-1) for piece in x.split(256)])
    valid = y >= 0
    wrong = (pred != y) & valid
    ids = final.flatten().long()
    ids = ids.cumsum(0)-ids
    total = int((valid & final).sum())
    return dict(words=total, exact=total-int(ids[wrong.flatten()].unique().numel()),
                internal=total-int(ids[(wrong & ~final).flatten()].unique().numel()),
                ending_errors=int((wrong & final).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--adapt", type=int, default=6)
    args = parser.parse_args()
    if args.width % 32 or args.width < 32 or args.epochs < 1 or args.adapt < 0:
        parser.error("use positive epochs, nonnegative adaptation and a positive width divisible by 32")
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, LETTERS, Tagger, tensors, convert, write_tensors
    root = args.directory
    torch.manual_seed(291226)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Tagger(len(IDS)+1, args.width, [len(LABELS)], .18).to(device)
    stats = dict(width=args.width, parameters=sum(p.numel() for p in net.parameters()), history=[])
    best = -1
    weights = root / "standalone.pt"
    dev = tensors(examples(root / "dev.txt", None), device)
    for phase, epochs, sources, lr in [
        ("all", args.epochs, {"hadith", "pilot", "related"}, .003),
        ("adapt", args.adapt, {"pilot", "related"}, .0006),
    ]:
        if not epochs:
            continue
        if phase == "adapt":
            net.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        train = tensors(examples(root / "fit.txt", sources), device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.00012)
        print(phase, len(train[0]), device, flush=True)
        for epoch in range(1, epochs+1):
            net.train()
            for idx in torch.randperm(len(train[0]), device=device).split(256):
                x, y, final = [t[idx] for t in train]
                optimizer.zero_grad(set_to_none=True)
                scores = net(x)[0]
                loss = F.cross_entropy(scores.transpose(1, 2), y, reduction="none")
                loss = (loss * (1+.5*final)).sum() / (y >= 0).sum().clamp_min(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
            result = dict(phase=phase, epoch=epoch, **measure(net, dev))
            stats["history"].append(result)
            if result["exact"] > best:
                best = result["exact"]
                stats["selected"] = len(stats["history"])
                torch.save(net.state_dict(), weights)
            print(result, flush=True)
        del train
    net.cpu().load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    artifact = root / "standalone-q8_0.gguf"
    writer = convert.Writer(str(artifact), "q8_0")
    writer.header(name="CrispTashkeel Arabic standalone research", author="CrispStrobe",
                  licence="CC-BY-4.0", url="https://github.com/CrispStrobe/CrispNLP", language="ar",
                  source=weights, **{"rnn.kind": "lstm", "rnn.layers": 2, "rnn.merge": "sum"},
                  window=128, overlap=64, unknown_id=0)
    writer.characters(IDS | {"ٱ": IDS["ا"]}, set(range(0x64b, 0x653)) | {0x670, 0x640})
    writer.heads([("marks", LABELS, LETTERS + "ٱ")])
    write_tensors(writer, net, ["marks"])
    stats.update(bytes=artifact.stat().st_size, sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
    (root / "neural.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
