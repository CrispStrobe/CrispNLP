"""Word-level Arabic context encoder, trained without teacher labels."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from standalone_data import decode

BUCKETS, WIDTH, LIMIT, SLOTS = 32768, 64, 48, 9
DILATIONS = (1, 2, 1)


@lru_cache(maxsize=200000)
def features(word):
    # Include the full word, both edges through four letters and a length feature.
    values = [word]
    for i in range(1, 5):
        values.extend((word[:i], word[-i:]))
    values.append(chr(min(len(word), 12)))
    indices = []
    for i, text in enumerate(values):
        h = i+1
        for c in text:
            h = (h*257 + ord(c)) & 0xffffffff
        indices.append(1 + ((h ^ (h >> 16))*2654435761 & 0xffffffff) % (BUCKETS-1))
    return indices


def windows(path):
    with path.open() as stream:
        for line in stream:
            source, raw = line.split("\t")
            row = decode(raw)
            for start in range(0, len(row), LIMIT):
                yield source, row[start:start+LIMIT]


def data(path):
    xs, ys, related = [], [], []
    for source, row in windows(path):
        x = np.zeros((LIMIT, 10), dtype=np.int32)
        y = np.full((LIMIT, SLOTS), -100, dtype=np.int16)
        for i, (word, labels) in enumerate(row):
            x[i] = features(word)
            if min(labels) < 0 or max(labels) == 0:
                continue
            n = min(len(word)-1, SLOTS-1)
            y[i, :n] = labels[:n]
            y[i, -1] = labels[-1]
        xs.append(x)
        ys.append(y)
        related.append(source != "hadith")
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.tensor(related)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.EmbeddingBag(BUCKETS, WIDTH, mode="sum", padding_idx=0)
        nn.init.normal_(self.embed.weight, std=.12)
        self.layers = nn.ModuleList(nn.Linear(WIDTH*3, WIDTH) for _ in DILATIONS)
        self.norms = nn.ModuleList(nn.LayerNorm(WIDTH) for _ in DILATIONS)
        self.out = nn.Linear(WIDTH, SLOTS*15)

    def forward(self, x):
        keep = (x[:, :, :1] != 0)
        h = self.embed(x.reshape(-1, 10)).view(*x.shape[:2], WIDTH)
        h = F.dropout(h, .12, self.training)
        for d, linear, norm in zip(DILATIONS, self.layers, self.norms):
            padded = F.pad(h, (0, 0, d, d))
            conv = torch.cat((padded[:, :-2*d], h, padded[:, 2*d:]), -1)
            h = norm(h + F.dropout(F.gelu(linear(conv)), .12, self.training))*keep
        return self.out(h).view(*h.shape[:2], SLOTS, 15)


def export(path, model):
    with path.open("wb") as stream:
        stream.write(b"crisp-arabic-words-1\n")
        for t in model.state_dict().values():
            stream.write(t.detach().cpu().numpy().astype("<f4").tobytes())


@torch.no_grad()
def score(model, dev):
    model.eval()
    x, y, _ = dev
    pred = torch.cat([model(piece).argmax(-1) for piece in x.split(128)])
    valid = y >= 0
    hit = (pred == y) | ~valid
    # Long words have no internal slots after position eight. Only a proxy for selection.
    return dict(words=int(valid.any(-1).sum()), slot_matches=int((hit.all(-1) & valid.any(-1)).sum()),
                letters=int(valid.sum()), correct=int((valid & hit).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--adapt", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.adapt < 0:
        parser.error("invalid epoch count")
    root = args.directory
    torch.manual_seed(291226)
    torch.set_num_threads(3)
    dev = data(root / "dev.txt")
    x, y, related = data(root / "fit.txt")
    net = Encoder()
    stats = dict(blocks=len(x), related=int(related.sum()), history=[])
    print(stats, flush=True)
    file = root / "words.bin"
    checkpoint = root / "words.pt"
    best = -1
    for phase, epochs, indices, lr in (("all", args.epochs, torch.arange(len(x)), .006),
                                        ("adapt", args.adapt, torch.where(related)[0], .001)):
        if not epochs:
            continue
        if phase == "adapt":
            net.load_state_dict(torch.load(checkpoint, weights_only=True))
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00025)
        for epoch in range(epochs):
            started = time.monotonic()
            net.train()
            for batch in indices[torch.randperm(len(indices))].split(128):
                opt.zero_grad(set_to_none=True)
                target = y[batch].long()
                scores = net(x[batch])
                loss = F.cross_entropy(scores.flatten(0, 2), target.flatten(), reduction="sum")
                loss = loss / (target >= 0).sum().clamp_min(1)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            result = dict(phase=phase, epoch=epoch+1, **score(net, dev))
            stats["history"].append(result)
            if result["slot_matches"] > best:
                best = result["slot_matches"]
                stats["selected"] = len(stats["history"])
                torch.save(net.state_dict(), checkpoint)
                export(file, net)
            print(result, round(time.monotonic()-started, 2), flush=True)
    net.load_state_dict(torch.load(checkpoint, weights_only=True))
    with torch.no_grad():
        np.save(root / "probe.npy", net(dev[0][:10]).numpy())
    stats.update(bytes=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    (root / "word-training.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
