"""Learn bare letters and all 14 marks jointly with source-specific spelling cues."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_beam_context import bucket, digest, rows
from train_beam_patterns import centers, neighbor

SIZE, D, H, GROUPS, SEED = 32768, 32, 96, 7, 301231


@lru_cache(maxsize=250000)
def center(word, domain):
    result = []
    for j, keys in enumerate(centers(word, "1"*len(word))):
        # The fourth channel is based on the source, never the gold mark mask.
        pos, end = str(j), str(len(word)-1-j)
        clues = (domain, domain+word[j], domain+word[j]+end, domain+word[:2]+pos)
        result.append(keys[:3]+[bucket(3, word+":"+end, SIZE)]+keys[4:]+
                      [bucket(16+k, v, SIZE) for k, v in enumerate(clues)])
    return result


@lru_cache(maxsize=150000)
def outer(left, right):
    return [bucket(20+k, v, SIZE) for k, v in enumerate((left, left[-2:], right, right[:2]))]


def domain_for(source):
    return {"pilot": "p", "related": "r", "hadith": "h"}.get(source, "t")


def features(words, i, domain):
    padded = ["^", "^"]+words+["$", "$"]
    sides = neighbor(padded[i+1])+neighbor(padded[i+3])+outer(padded[i], padded[i+4])
    return [x+sides for x in center(words[i], domain)]


def examples(paths, development=False):
    blocks, pending = [], []
    total = 0
    for path in paths:
        for source, row in rows(path):
            domain = "p" if development else domain_for(source)
            words = [w for w, _ in row]
            for i, (word, tags) in enumerate(row):
                if "f" in tags or not tags.strip("0"):
                    continue
                for keys, label in zip(features(words, i, domain), tags, strict=True):
                    pending.append(keys+[int(label, 16), total, int(domain in ("p", "r"))])
                total += 1
                if len(pending) >= 32768:
                    blocks.append(np.asarray(pending, dtype=np.int32))
                    pending = []
    if pending:
        blocks.append(np.asarray(pending, dtype=np.int32))
    data = torch.from_numpy(np.concatenate(blocks))
    return data[:, :-3].contiguous(), data[:, -3].long(), data[:, -2].long(), data[:, -1].bool(), total


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.EmbeddingBag(SIZE, D, mode="sum")
        self.hidden = nn.Linear(GROUPS*D, H)
        self.head = nn.Linear(H, 15)
        nn.init.normal_(self.embed.weight, std=.12)

    def forward(self, x):
        z = self.embed(x.reshape(-1, 4)).reshape(-1, GROUPS*D)
        return self.head(F.relu(self.hidden(F.dropout(z, .10, self.training))))

    def save(self, path):
        with path.open("wb") as stream:
            stream.write(b"JLT1")
            for p in self.parameters():
                stream.write(p.detach().numpy().astype("<f4").tobytes())

    def load(self, path):
        with path.open("rb") as stream, torch.no_grad():
            if stream.read(4) != b"JLT1":
                raise ValueError("invalid joint model")
            for p in self.parameters():
                p.copy_(torch.from_numpy(np.fromfile(stream, "<f4", count=p.numel()).reshape(p.shape)))
            if stream.read():
                raise ValueError("trailing bytes")
        return self.eval()


def train(data, split, out, *, expanded=False, specialist=False):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    if specialist and not expanded:
        raise ValueError("the specialist needs the expanded corpus and calibration set")
    development = split/"calibration.txt" if specialist else data/"dev.txt"
    dx, dy, dg, _, dev = examples([development], not specialist)
    extra = split/("training.txt" if expanded else "extra.txt")
    x, y, _, related, scored = examples([extra] if specialist else [data/"fit.txt", extra])
    inventory = split/("expanded-data.json" if expanded else "transfer-data.json")
    info = dict(seed=SEED, sources=digest(data/"sources.json"), split=digest(inventory),
                words=scored, letters=len(y), bare=int((y == 0).sum()), related=int(related.sum()),
                dev=dev, history=[])
    print(info, flush=True)
    net = Joint()
    path = out/"joint.bin"
    best = -1
    phases = [("all", 4, torch.arange(len(y)), .006), ("domain", 2, torch.where(related)[0], .0015)]
    if specialist:
        phases = [("tashkeela", 6, torch.arange(len(y)), .006)]
    for phase, epochs, indices, lr in phases:
        if phase == "domain":
            net.load(path)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0004)
        for epoch in range(epochs):
            net.train()
            for batch in indices[torch.randperm(len(indices))].split(8192):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x[batch]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            net.eval()
            with torch.no_grad():
                labels = net(dx).argmax(1)
                exact = dev-len(torch.unique(dg[labels != dy]))
                mask = dev-len(torch.unique(dg[(labels == 0) != (dy == 0)]))
            info["history"].append(dict(phase=phase, epoch=epoch+1, exact=exact, mask=mask))
            print(info["history"][-1], flush=True)
            if exact > best:
                best = exact
                net.save(path)
    info.update(best=best, sha256=digest(path), bytes=path.stat().st_size)
    (out/"joint-fit.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "split", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--specialist", action="store_true")
    train(**vars(parser.parse_args()))
