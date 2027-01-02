"""Train an independent Arabic bidirectional GRU and fold the source vector into its GGUF."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from expand_joint_data import digest
from standalone import records
from train_attention import Block, windows

WIDTH, HEADS, LAYERS, SEED = 384, 8, 3, 301236
CATEGORY = {"pilot": 0, "related": 1, "hadith": 2}
TARGET = 3


class SourceGRU(nn.Module):
    def __init__(self, vocabulary):
        super().__init__()
        self.embed = nn.Embedding(vocabulary, WIDTH)
        self.source = nn.Embedding(4, WIDTH)
        nn.init.normal_(self.source.weight, std=.12)
        self.rnn = nn.GRU(WIDTH, WIDTH//2, LAYERS, dropout=.18, batch_first=True, bidirectional=True)
        self.norm = nn.LayerNorm(WIDTH)
        self.attn = nn.ModuleList(Block(WIDTH, HEADS) for _ in range(2))
        self.ff = nn.ModuleDict(dict(up=nn.Linear(WIDTH, WIDTH*4), down=nn.Linear(WIDTH*4, WIDTH//2)))
        self.head_norm = nn.LayerNorm(WIDTH//2)
        self.head = nn.ModuleDict(dict(marks=nn.Linear(WIDTH//2, 15)))

    def forward(self, ids, domain):
        x = self.embed(ids)+self.source(domain)[:, None, :]
        h = self.norm(x+self.rnn(F.dropout(x, .12, self.training))[0])
        for block in self.attn:
            h = block(h)
        y = self.head_norm(self.ff.down(F.gelu(self.ff.up(h))))
        return self.head.marks(F.dropout(y, .12, self.training))

    def export(self, target, weights, dtype, *, probe=False):
        from arabic import IDS, LABELS, LETTERS, convert
        writer = convert.Writer(str(target), dtype)
        writer.header(name="CrispNLP Arabic source-conditioned GRU experiment", author="CrispStrobe",
                      licence="Private research", url="https://github.com/CrispStrobe/CrispNLP",
                      language="ar", source=weights, **{"rnn.kind": "gru", "rnn.layers": LAYERS,
                      "rnn.merge": "concat"}, residual=True, window=128, overlap=64, unknown_id=0,
                      attention_layers=len(self.attn), attention_heads=HEADS)
        writer.characters(IDS | {"ٱ": IDS["ا"]}, set(range(0x64b, 0x653)) | {0x670, 0x640})
        heads = [("marks", LABELS, LETTERS + "ٱ")]
        if probe:
            # Training only. Expose the normalized input of the real mark classifier.
            heads.append(("hidden", [""]*(WIDTH//2), LETTERS))
        writer.heads(heads)
        state = self.state_dict()
        writer.tensor("embed.weight", (state["embed.weight"]+state["source.weight"][TARGET]).numpy())
        for layer in range(LAYERS):
            for direction, suffix in (("fwd", ""), ("bwd", "_reverse")):
                for key, name in (("wx", "weight_ih"), ("wh", "weight_hh"),
                                  ("bx", "bias_ih"), ("bh", "bias_hh")):
                    v = state[f"rnn.{name}_l{layer}{suffix}"].numpy()
                    writer.tensor(f"rnn.{layer}.{direction}.{key}", v.T if key == "wh" else v, matrix=key == "wx")
        for key, v in state.items():
            if not key.startswith(("embed.", "source.", "rnn.")):
                writer.tensor(key, v.numpy(), matrix=key.startswith(("attn.", "ff.")) and v.ndim == 2)
        if probe:
            writer.tensor("head.hidden.weight", np.eye(WIDTH//2, dtype=np.float32))
            writer.tensor("head.hidden.bias", np.zeros(WIDTH//2, dtype=np.float32))
        writer.close()


def prepare(paths, device, aligned=False):
    from arabic import IDS
    buckets = defaultdict(list)
    totals = [0]*4
    for path in paths:
        for name, row in records(path):
            domain = CATEGORY.get(name, TARGET)
            if aligned:
                # Match unpadded inference windows. Each real letter contributes to the loss once.
                ids = [IDS[c] for c in " ".join(w for w, _ in row)]
                labels = []
                for word, tags in row:
                    valid = min(tags) >= 0 and max(tags) > 0
                    totals[domain] += int(valid)
                    labels.extend((c, t if valid else -100, int(i+1 == len(word)))
                                  for i, (c, t) in enumerate(zip(word, tags, strict=True)))
                start = 0
                for chunk, keep in windows(ids):
                    if not keep:
                        continue
                    seq = [(c, -100, 0) for c in chunk]
                    for pos in keep:
                        c, t, last = labels[start]
                        if IDS[c] != chunk[pos]:
                            raise ValueError("window misalignment")
                        seq[pos] = (chunk[pos], t, last)
                        start += 1
                    buckets[len(seq)].append((domain, seq))
                if start != len(labels):
                    raise ValueError("missing letters")
                continue
            seq = []
            for word, tags in row:
                if len(word) > 128:
                    raise ValueError("word exceeds window")
                if seq and len(seq)+1+len(word) > 128:
                    buckets[((len(seq)+7)//8)*8].append((domain, seq))
                    seq = []
                if seq:
                    seq.append((1, -100, 0))
                valid = min(tags) >= 0 and max(tags) > 0
                totals[domain] += int(valid)
                seq.extend((IDS[c], t if valid else -100, int(i+1 == len(word)))
                           for i, (c, t) in enumerate(zip(word, tags, strict=True)))
            if seq:
                buckets[((len(seq)+7)//8)*8].append((domain, seq))
    data = {}
    for width in list(buckets):
        items = buckets.pop(width)
        matrix = np.full((len(items), width, 3), (0, -100, 0), dtype=np.int16)
        for i, (_, seq) in enumerate(items):
            matrix[i, :len(seq)] = seq
        data[width] = (torch.tensor([a for a, _ in items], device=device),
                       torch.from_numpy(matrix).long().transpose(1, 2).contiguous().to(device))
    return data, totals


@torch.no_grad()
def evaluate(net, path, device):
    from arabic import IDS
    net.eval()
    groups = defaultdict(list)
    gold, group = [], []
    total = 0
    for _, row in records(path):
        start = len(gold)
        ids = [IDS[c] for c in " ".join(w for w, _ in row)]
        for seq, keep in windows(ids):
            groups[len(seq)].append((seq, keep, start))
            start += len(keep)
        for w, tags in row:
            valid = min(tags) >= 0 and max(tags) > 0
            gold.extend(tags if valid else [-100]*len(w))
            group.extend([total]*len(w))
            total += int(valid)
        if start != len(gold):
            raise ValueError("window coverage")
    pred = torch.empty(len(gold), dtype=torch.long, device=device)
    for width, items in groups.items():
        for offset in range(0, len(items), 256):
            batch = items[offset:offset+256]
            x = torch.tensor([seq for seq, _, _ in batch], device=device)
            y = net(x, x.new_full((len(x),), TARGET)).argmax(-1)
            src, dst = [], []
            for i, (_, keep, start) in enumerate(batch):
                src.extend(i*width+j for j in keep)
                dst.extend(range(start, start+len(keep)))
            pred[dst] = y.flatten()[src]
    ref = np.asarray(gold)
    got = pred.cpu().numpy()
    wrong = (ref >= 0) & (ref != got)
    return dict(words=total, exact=total-len(np.unique(np.asarray(group)[wrong])),
                letters_wrong=int(wrong.sum()), placement_wrong=int(((ref >= 0) & ((ref == 0) != (got == 0))).sum()))


def train(runtime, data, expanded, out, specialize=None):
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import IDS
    if not torch.cuda.is_available():
        raise ValueError("use a CUDA training worker")
    device = "cuda"
    out.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(3)
    print(torch.cuda.get_device_name(), flush=True)
    data_info = json.loads((expanded/"expanded-data.json").read_text())
    if data_info["sources"] != digest(data/"sources.json") or data_info["calibration"] != digest(expanded/"calibration.txt"):
        raise ValueError("training inventory mismatch")
    paths = [expanded/"training.txt"]
    if not specialize:
        paths.insert(0, data/"fit.txt")
    batches, totals = prepare(paths, device, aligned=bool(specialize))
    if sum(totals[:3]) != (0 if specialize else 2266466) or totals[3] != sum(
            v["scored"] for v in data_info["works"].values() if v["role"] == "training"):
        raise ValueError("training counts changed")
    net = SourceGRU(len(IDS)+1).to(device)
    stats = dict(seed=SEED, split=digest(expanded/"expanded-data.json"), sources=totals,
                 parameters=sum(p.numel() for p in net.parameters()), history=[])
    best, steps, epochs = -1, 0, 10
    weights = out/"gru.pt"
    if specialize:
        if out.resolve() == specialize.resolve():
            raise ValueError("use a separate destination")
        path = specialize/"gru-fit.json"
        stats = json.loads(path.read_text())
        if stats["split"] != digest(expanded/"expanded-data.json") or len(stats["history"]) != 10:
            raise ValueError("wrong initial run")
        net.load_state_dict(torch.load(specialize/"gru.pt", map_location=device, weights_only=True))
        before = stats["history"][stats["selected"]-1]
        if evaluate(net, expanded/"calibration.txt", device) != before:
            raise ValueError("initial checkpoint differs")
        best, epochs = before["exact"], 4
        stats["specialization"] = dict(initial=digest(path), selected=stats["selected"], words=totals[3])
        torch.save(net.state_dict(), weights)
    print(stats, flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    scale = torch.amp.GradScaler("cuda", init_scale=1024)
    for epoch in range(epochs):
        start = time.monotonic()
        net.train()
        order = [(width, idx) for width, (domain, _) in batches.items()
                 for idx in torch.randperm(len(domain), device=device).split(min(512, 24576//width))]
        random.shuffle(order)
        for width, idx in order:
            warm = min(1., (steps+1)/250)
            rate = .00015+.00185*(1+math.cos(math.pi*steps/(len(order)*epochs)))/2
            if specialize:
                warm = min(1., (steps+1)/50)
                rate = .00002+.00038*(1+math.cos(math.pi*steps/(len(order)*epochs)))/2
            opt.param_groups[0]["lr"] = rate*warm
            domain, records = batches[width]
            ids, gold, last = records[idx].unbind(1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = net(ids, domain[idx])
                loss = F.cross_entropy(logits.reshape(-1, 15), gold.flatten(), reduction="none")
                loss = (loss*(1+.35*last.flatten())).sum()/(gold >= 0).sum().clamp_min(1)
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            scale.step(opt)
            scale.update()
            steps += 1
            if steps in (1, 100, 400):
                print("step", steps, float(loss.detach()), int(time.monotonic()-start), flush=True)
        scores = evaluate(net, expanded/"calibration.txt", device)
        if scores["words"] != 8057:
            raise ValueError("calibration coverage")
        print(epoch+1, scores, round(time.monotonic()-start, 1), flush=True)
        stats["history"].append(scores)
        if scores["exact"] > best:
            best = scores["exact"]
            stats["selected"] = len(stats["history"])
            torch.save(net.state_dict(), weights)
    net.cpu().load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for precision in ("f32", "q8_0"):
        path = out/("gru-"+precision+".gguf")
        net.export(path, weights, precision)
        stats[precision] = dict(sha256=digest(path), bytes=path.stat().st_size)
    # A small deterministic probe allows separate hosted native export checks.
    torch.manual_seed(SEED)
    ids = torch.randint(1, len(IDS)+1, (8, 128))
    with torch.no_grad():
        scores = net.eval()(ids, torch.full((len(ids),), TARGET)).numpy()
    np.savez(out/"gru-probe.npz", ids=ids.numpy(), scores=scores)
    stats["probe"] = digest(out/"gru-probe.npz")
    (out/"gru-fit.json").write_text(json.dumps(stats, indent=2)+"\n")
    print("exported", stats["q8_0"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "expanded", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--specialize", type=Path)
    train(**vars(parser.parse_args()))
