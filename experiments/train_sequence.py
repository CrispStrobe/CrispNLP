"""Train a two-layer word BiLSTM with an independent letter spelling path."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import struct
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_beam_context import bucket, digest, rows
from train_beam_patterns import centers
from train_joint_letters import domain_for

SIZE, HIDDEN, SEED = 32768, 80, 311201
BLOCK, PAD = 64, 8


@lru_cache(maxsize=250000)
def lexical(word, domain):
    # The same source tag is used throughout a report. No native input contains a mark mask.
    values = (word, word[1:] if word[0] in "وف" else word, word[:4],
              word[:1], word[:2], word[:3], word[-1:], word[-2:], word[-3:],
              str(len(word)), domain, domain+word[:2])
    return [bucket(24+i, key, SIZE) for i, key in enumerate(values)]


@lru_cache(maxsize=250000)
def spelling(word):
    keys = centers(word, "1"*len(word))
    return [row[:3]+[bucket(3, word+":"+str(len(word)-1-i), SIZE)]+row[4:]
            for i, row in enumerate(keys)]


def blocks(row):
    for start in range(0, len(row), BLOCK):
        chunk = row[start:start+BLOCK]
        yield ((len(chunk)+PAD-1)//PAD)*PAD, chunk


class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.lex = nn.EmbeddingBag(SIZE, 32, mode="sum")
        self.char = nn.EmbeddingBag(SIZE, 24, mode="sum")
        self.rnn = nn.LSTM(128, HIDDEN, 2, dropout=.2, batch_first=True, bidirectional=True)
        self.context = nn.Linear(2*HIDDEN, 128)
        self.local = nn.Linear(72, 128, bias=False)
        self.head = nn.Linear(128, 15)
        for t in (self.lex, self.char):
            nn.init.normal_(t.weight, std=.12)

    def forward(self, words, letters, which):
        n, width = words.shape[:2]
        x = self.lex(words.clamp_min(0).reshape(-1, 3)).reshape(n, width, 128)
        x = x.masked_fill((words == -1).all(-1, keepdim=True), 0.)
        h = self.rnn(F.dropout(x, .18, self.training))[0]
        u = self.context(F.dropout(h, .18, self.training)).reshape(-1, 128)
        v = self.char(letters.reshape(-1, 4)).reshape(-1, 72)
        y = F.relu(u[which]+self.local(F.dropout(v, .15, self.training)))
        return self.head(F.dropout(y, .15, self.training))

    def export(self, path):
        with path.open("wb") as stream:
            stream.write(struct.pack("<4sff", b"CJS1", 1., 1.))
            for p in self.parameters():
                stream.write(p.detach().numpy().astype("<f4").tobytes())


def prepare(paths, balanced=False):
    # Group by padded word length. Store variable letter counts as slices into a flat array.
    chunks = defaultdict(list)
    letters, pending = [], []
    total = 0
    sources = defaultdict(int)
    for path in paths:
        for name, row in rows(path):
            domain = domain_for(name)
            for width, words in blocks(row):
                feats = np.full((width, 12), -1, np.int32)
                start = total
                for i, (word, tags) in enumerate(words):
                    feats[i] = lexical(word, domain)
                    if "f" in tags or not tags.strip("0"):
                        continue
                    sources[name] += 1
                    for j, (keys, t) in enumerate(zip(spelling(word), tags, strict=True)):
                        pending.append(keys+[i, int(t, 16), int(j+1 == len(word))])
                        total += 1
                if total > start:
                    chunks[width].append((feats, start, total-start, name))
                if len(pending) >= 32768:
                    letters.append(np.asarray(pending, dtype=np.int32))
                    pending = []
    if pending:
        letters.append(np.asarray(pending, dtype=np.int32))
    sets = {}
    for width, group in chunks.items():
        x, start, count, source = zip(*group)
        sets[width] = torch.from_numpy(np.stack(x)), torch.tensor(start), torch.tensor(count)
        if balanced:
            # Expected words per source are proportional to sqrt(training words).
            rates = torch.tensor([320/math.sqrt(sources[k]) for k in source])
            sets[width] += (rates,)
    return sets, torch.from_numpy(np.concatenate(letters)), dict(sources)


def batch(group, labels, idx):
    words, start, count = group[:3]
    n = count[idx]
    owner = torch.repeat_interleave(torch.arange(len(idx)), n)
    positions = torch.arange(len(owner))+(start[idx]-n.cumsum(0)+n)[owner]
    y = labels[positions]
    return (words[idx], y[:, :12], owner*words.size(1)+y[:, 12]), y[:, 13].long(), y[:, 14]


@torch.no_grad()
def evaluate(net, data):
    net.eval()
    groups, labels, sources = data
    words = correct = placed = 0
    for group in groups.values():
        for idx in torch.arange(len(group[0])).split(128):
            args, gold, _ = batch(group, labels, idx)
            pred = net(*args).argmax(1)
            owner = args[-1]
            n = len(owner.unique())
            words += n
            correct += n-len(owner[pred != gold].unique())
            placed += n-len(owner[(pred == 0) != (gold == 0)].unique())
    assert words == sum(sources.values())
    return dict(words=words, exact=correct, placement=placed)


def batches(groups, balanced):
    order = []
    for width, group in groups.items():
        if balanced:
            rates = group[3]
            copies = (rates+torch.rand_like(rates)).long()
            indices = torch.repeat_interleave(torch.arange(len(rates)), copies)
            indices = indices[torch.randperm(len(indices))]
        else:
            indices = torch.randperm(len(group[0]))
        if len(indices):
            order.extend((width, idx) for idx in indices.split(4096//width))
    random.shuffle(order)
    return order


def train(data, expanded, out, balanced=False):
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    random.seed(SEED)
    out.mkdir(exist_ok=True, parents=True)
    split = expanded/"expanded-data.json"
    manifest = json.loads(split.read_text())
    assert manifest["sources"] == digest(data/"sources.json")
    assert manifest["calibration"] == digest(expanded/"calibration.txt")
    dev = prepare([expanded/"calibration.txt"])
    groups, labels, sources = prepare([data/"fit.txt", expanded/"training.txt"], balanced)
    assert sum(sources.values()) == 3118491 and len(labels) == 12070847
    assert sum(dev[2].values()) == 8057
    net = Sequence()
    meta = dict(seed=SEED, split=digest(split), sources=sources, letters=len(labels),
                parameters=sum(p.numel() for p in net.parameters()), history=[])
    if balanced:
        meta["sampling_scale"] = 320
    print(meta, flush=True)
    epochs, steps, best = 9, 0, -1
    optimizer = torch.optim.AdamW(net.parameters(), lr=.004)
    path = out/"sequence.bin"
    for epoch in range(epochs):
        start = time.monotonic()
        net.train()
        order = batches(groups, balanced)
        trained_words = 0
        for index, (width, idx) in enumerate(order):
            progress = (epoch+index/len(order))/epochs if balanced else steps/(len(order)*epochs)
            rate = .00025+.00375*(1+math.cos(math.pi*progress))/2
            optimizer.param_groups[0]["lr"] = rate*min(1., (steps+1)/150)
            args, gold, last = batch(groups[width], labels, idx)
            if balanced:
                trained_words += int(last.sum())
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(*args), gold, reduction="none")
            loss = (loss*(1+.3*last)).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        score = evaluate(net, dev)
        if balanced:
            score["training_words"] = trained_words
        meta["history"].append(score)
        print(epoch+1, score, round(time.monotonic()-start, 1), flush=True)
        if score["exact"] > best:
            best = score["exact"]
            net.export(path)
            meta.update(epoch=epoch+1, sha256=digest(path), bytes=path.stat().st_size)
        (out/"sequence-fit.json").write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "expanded", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--balanced", action="store_true")
    train(**vars(parser.parse_args()))
