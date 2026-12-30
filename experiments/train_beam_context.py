"""Learn context corrections to lexical reading frequencies from the screened Arabic split."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEED, DIM, INPUTS, OUTPUTS, MAX_READINGS = 301201, 24, 16384, 8192, 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bucket(channel, key, size):
    h = (14695981039346656037 ^ channel)*1099511628211
    for byte in key.encode():
        h = ((h ^ byte)*1099511628211) & 0xffffffffffffffff
    return (h ^ (h >> 32)) % size


@lru_cache(maxsize=150000)
def context(word):
    return [bucket(i, value, INPUTS) for i, value in enumerate((word, word[:2], word[-2:], word[-1:]))]


@lru_cache(maxsize=150000)
def reading(word, tags):
    form = word+":"+tags
    return [bucket(i, value, OUTPUTS) for i, value in enumerate((form, form[:-1], tags, tags[-1]))]


def rows(path):
    with path.open() as stream:
        for line in stream:
            source, raw = line.split("\t")
            yield source, [token.split(":") for token in raw.split()]


def key(word, tags):
    return word, tuple(c == "0" for c in tags)


def inventory(path):
    groups = defaultdict(Counter)
    scored = 0
    for _, row in rows(path):
        for word, tags in row:
            if "f" not in tags and tags.strip("0"):
                scored += 1
                groups[key(word, tags)][tags] += 1
    choices, ids, priors = {}, [], []
    for group, counts in groups.items():
        labels = [tag for tag, n in counts.most_common(MAX_READINGS) if n >= 3]
        if len(labels) < 2:
            continue
        choices[group] = len(ids), {label: i for i, label in enumerate(labels)}
        ids.append([reading(group[0], tag) for tag in labels]+[[0]*4]*(MAX_READINGS-len(labels)))
        priors.append([np.log(counts[tag]) for tag in labels]+[-1e9]*(MAX_READINGS-len(labels)))
    return scored, choices, torch.tensor(ids, dtype=torch.int32), torch.tensor(priors, dtype=torch.float32)


def examples(path, choices):
    blocks = []
    pending = []
    for source, row in rows(path):
        words = ["^", "^"]+[word for word, _ in row]+["$", "$"]
        for i, (word, tags) in enumerate(row):
            item = choices.get(key(word, tags))
            if item is None or tags not in item[1]:
                continue
            pending.append(context(words[i])+context(words[i+1])+context(words[i+3])+context(words[i+4])+
                           [item[0], item[1][tags], int(source != "hadith")])
            if len(pending) == 32768:
                blocks.append(np.asarray(pending, dtype=np.int32))
                pending = []
    if pending:
        blocks.append(np.asarray(pending, dtype=np.int32))
    data = torch.from_numpy(np.concatenate(blocks))
    return data[:, :16].contiguous(), data[:, 16].long(), data[:, 17].long(), data[:, 18].bool()


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.words = nn.EmbeddingBag(INPUTS, DIM, mode="sum")
        self.hidden = nn.Linear(4*DIM, DIM)
        self.labels = nn.EmbeddingBag(OUTPUTS, DIM, mode="sum")
        nn.init.normal_(self.words.weight, std=.12)
        nn.init.normal_(self.labels.weight, std=.08)

    def forward(self, words, labels):
        h = self.words(words.reshape(-1, 4)).reshape(-1, 4*DIM)
        h = torch.tanh(self.hidden(F.dropout(h, .18, self.training)))
        v = self.labels(labels.reshape(-1, 4)).reshape(len(words), -1, DIM)
        return (v*h[:, None]).sum(-1)

    def save(self, path):
        with path.open("wb") as stream:
            stream.write(b"BCX1")
            for param in self.parameters():
                stream.write(param.detach().numpy().astype("<f4").tobytes())

    def load(self, path):
        data = path.read_bytes()
        if data[:4] != b"BCX1":
            raise ValueError("unexpected context model")
        pos = 4
        with torch.no_grad():
            for param in self.parameters():
                values = np.frombuffer(data, "<f4", count=param.numel(), offset=pos)
                param.copy_(torch.from_numpy(values.copy()).reshape(param.shape))
                pos += values.nbytes
        if pos != len(data):
            raise ValueError("unexpected context model length")
        return self.eval()


def main():
    directory, target = map(Path, sys.argv[1:])
    target.mkdir()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    fit = directory/"fit.txt"
    scored, choices, labels, prior = inventory(fit)
    x, group, y, related = examples(fit, choices)
    dx, dg, dy, _ = examples(directory/"dev.txt", choices)
    info = dict(seed=SEED, sources=digest(directory/"sources.json"), scored=scored, groups=len(choices),
                train=len(y), domain=int(related.sum()), dev=len(dy), frequent=int((dy == 0).sum()), history=[])
    print(info, flush=True)
    net = Context()
    best = -1
    path = target/"context.bin"
    for phase, epochs, indices, lr in (("all", 4, torch.arange(len(y)), .008),
                                       ("domain", 2, torch.where(related)[0], .002)):
        if phase == "domain":
            net.load(path)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        for epoch in range(epochs):
            net.train()
            for batch in indices[torch.randperm(len(indices))].split(2048):
                opt.zero_grad(set_to_none=True)
                g = group[batch]
                loss = F.cross_entropy(net(x[batch], labels[g])+prior[g], y[batch])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
                opt.step()
            net.eval()
            with torch.no_grad():
                scores = net(dx, labels[dg])+prior[dg]
                exact = int((scores.argmax(1) == dy).sum())
            info["history"].append(dict(phase=phase, epoch=epoch+1, exact=exact))
            print(info["history"][-1], flush=True)
            if exact > best:
                best = exact
                net.save(path)
    info.update(best=best, sha256=digest(path), bytes=path.stat().st_size)
    (target/"context.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    main()
