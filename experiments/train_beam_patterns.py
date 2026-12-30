"""Predict nonempty Arabic marks from spelling, mark positions and neighboring words."""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_beam_context import bucket, digest, rows

SEED, SIZE, DIM, HIDDEN = 301202, 32768, 24, 64


@lru_cache(maxsize=150000)
def neighbor(word):
    return [bucket(i+12, value, SIZE) for i, value in enumerate((word, word[:2], word[-2:], word[-1:]))]


@lru_cache(maxsize=250000)
def centers(word, mask):
    """Use only the positions of marks, never the identities of the surrounding vowels."""
    letters = "^^"+word+"$$"
    result = []
    for i, present in enumerate(mask):
        if present == "0":
            continue
        pos, end = str(i), str(len(word)-1-i)
        keys = (word+":"+pos, word[:2]+":"+pos, word[-2:]+":"+end, mask+":"+pos,
                word[i], letters[i+1:i+3], letters[i+2:i+4], letters[i+1:i+4],
                letters[i:i+3], letters[i+2:i+5], pos, end)
        result.append([bucket(j, key, SIZE) for j, key in enumerate(keys)])
    return result


def examples(path):
    blocks, pending = [], []
    total = 0
    for source, row in rows(path):
        words = ["^"]+[word for word, _ in row]+["$"]
        for i, (word, tags) in enumerate(row):
            if "f" in tags or not tags.strip("0"):
                continue
            mask = "".join("0" if t == "0" else "1" for t in tags)
            labels = [int(t, 16)-1 for t in tags if t != "0"]
            sides = neighbor(words[i])+neighbor(words[i+2])
            for features, label in zip(centers(word, mask), labels, strict=True):
                pending.append(features+sides+[label, total, int(source != "hadith")])
            total += 1
            if len(pending) >= 32768:
                blocks.append(np.asarray(pending, dtype=np.int32))
                pending = []
    if pending:
        blocks.append(np.asarray(pending, dtype=np.int32))
    data = torch.from_numpy(np.concatenate(blocks))
    return data[:, :20].contiguous(), data[:, 20].long(), data[:, 21].long(), data[:, 22].bool(), total


class Patterns(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.EmbeddingBag(SIZE, DIM, mode="sum")
        self.hidden = nn.Linear(5*DIM, HIDDEN)
        self.output = nn.Linear(HIDDEN, 14)
        nn.init.normal_(self.embed.weight, std=.12)

    def forward(self, keys):
        x = self.embed(keys.reshape(-1, 4)).reshape(-1, 5*DIM)
        return self.output(F.relu(self.hidden(F.dropout(x, .12, self.training))))

    def save(self, path):
        with path.open("wb") as stream:
            stream.write(b"BPT1")
            for p in self.parameters():
                stream.write(p.detach().numpy().astype("<f4").tobytes())

    def load(self, path):
        raw = path.read_bytes()
        if raw[:4] != b"BPT1":
            raise ValueError("unexpected pattern model")
        offset = 4
        with torch.no_grad():
            for p in self.parameters():
                v = np.frombuffer(raw, "<f4", count=p.numel(), offset=offset)
                p.copy_(torch.from_numpy(v.copy()).reshape(p.shape))
                offset += v.nbytes
        if offset != len(raw):
            raise ValueError("unexpected pattern model length")
        return self.eval()


def main():
    data, target = map(Path, sys.argv[1:])
    target.mkdir()
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    dx, dy, dg, _, dev = examples(data/"dev.txt")
    x, y, _, related, scored = examples(data/"fit.txt")
    info = dict(seed=SEED, sources=digest(data/"sources.json"), scored=scored, marks=len(y),
                domain=int(related.sum()), dev=dev, dev_marks=len(dy), history=[])
    print(info, flush=True)
    net = Patterns()
    path = target/"patterns.bin"
    best = -1
    for phase, epochs, indices, lr in (("all", 4, torch.arange(len(y)), .006),
                                       ("domain", 2, torch.where(related)[0], .0015)):
        if phase == "domain":
            net.load(path)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0004)
        for epoch in range(epochs):
            net.train()
            for batch in indices[torch.randperm(len(indices))].split(4096):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x[batch]), y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            schedule.step()
            net.eval()
            with torch.no_grad():
                correct = net(dx).argmax(1) == dy
                exact = dev-len(torch.unique(dg[~correct]))
            info["history"].append(dict(phase=phase, epoch=epoch+1, exact=exact, marks=int(correct.sum())))
            print(info["history"][-1], flush=True)
            if exact > best:
                best = exact
                net.save(path)
    info.update(best=best, sha256=digest(path), bytes=path.stat().st_size)
    (target/"patterns.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
