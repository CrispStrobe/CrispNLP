"""Add two pre-norm attention blocks to an Arabic Q8 recurrent encoder."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from adapt_recurrent import initialize
from paired_arabic import fetch
from standalone import records
from test_vowel_spelling import rules
from train_standalone import examples

HEADS = 4
LAYERS = 2


class Block(nn.Module):
    """Match the pinned GGUF runtime's head order, residual scaling and exact GELU."""
    def __init__(self, width, heads=HEADS):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width)
        self.out = nn.Linear(width, width)
        self.up = nn.Linear(width, 2*width)
        self.down = nn.Linear(2*width, width)
        # Exact identity before the first update, including the original projection.
        self.scale1 = nn.Parameter(torch.zeros(width))
        self.scale2 = nn.Parameter(torch.zeros(width))

    def forward(self, x, mask=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4)
        mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x+self.scale1*self.out(mixed.transpose(1, 2).reshape(b, t, d))
        return x+self.scale2*self.down(F.gelu(self.up(self.norm2(x))))


class Attention(nn.Module):
    def __init__(self, base, joint=False):
        super().__init__()
        self.base = base.requires_grad_(joint)
        self.blocks = nn.ModuleList(Block(base.embed.embedding_dim) for _ in range(LAYERS))

    def encode(self, ids):
        x = self.base.embed(ids)
        for layer in self.base.rnn:
            left, right = layer(x)[0].chunk(2, dim=-1)
            x = left+right
        return x

    def classify(self, x, mask=None):
        for block in self.blocks:
            x = block(x, mask)
        return self.base.heads[0](self.base.dense(x))

    def forward(self, ids):
        return self.classify(self.encode(ids))


def export(net, target, weights, dtype):
    from arabic import IDS, LABELS, LETTERS, convert, write_tensors
    writer = convert.Writer(str(target), dtype)
    writer.header(name="CrispTashkeel Arabic attention experiment", author="CrispStrobe",
                  licence="CC-BY-4.0", url="https://github.com/CrispStrobe/CrispNLP", language="ar",
                  source=weights, **{"rnn.kind": "lstm", "rnn.layers": 2, "rnn.merge": "sum"},
                  window=128, overlap=64, unknown_id=0, attention_layers=LAYERS, attention_heads=HEADS)
    writer.characters(IDS | {"ٱ": IDS["ا"]}, set(range(0x64b, 0x653)) | {0x670, 0x640})
    writer.heads([("marks", LABELS, LETTERS + "ٱ")])
    for name, value in net.blocks.state_dict().items():
        writer.tensor("attn."+name, value.detach().cpu().numpy(), matrix=value.ndim == 2)
    write_tensors(writer, net.base, ["marks"])


def windows(ids):
    # Yield the same unpadded windows and midpoint ownership as standalone.cpp.
    begin = done = 0
    while done < len(ids):
        last = begin+128 >= len(ids)
        nxt = len(ids) if last else min(begin+64, len(ids)-128)
        end = nxt if last else (nxt+begin+128)//2
        keep = [i-begin for i in range(done, end) if ids[i] != 1]
        yield ids[begin:begin+128], keep
        done, begin = end, nxt


class Development:
    @torch.no_grad()
    def __init__(self, rows, pilot, device):
        from arabic import IDS
        self.rows = rows
        buckets = defaultdict(list)
        count = 0
        for _, row in rows:
            text = " ".join(w for w, _ in row)
            for ids, keep in windows([IDS[c] for c in text]):
                buckets[len(ids)].append((ids, keep, count))
                count += len(keep)
        self.data = []
        self.pilot = torch.empty(count, device=device, dtype=torch.long)
        for batch in buckets.values():
            ids = torch.tensor([x for x, _, _ in batch], device=device)
            src, dst = [], []
            for i, (seq, keep, start) in enumerate(batch):
                src.extend(i*len(seq)+j for j in keep)
                dst.extend(range(start, start+len(keep)))
            src, dst = torch.tensor(src, device=device, dtype=torch.long), torch.tensor(dst, device=device, dtype=torch.long)
            self.pilot[dst] = pilot(ids)[0].argmax(-1).flatten()[src]
            self.data.append((ids, src, dst))

    @torch.no_grad()
    def score(self, net):
        net.eval()
        tags = torch.empty_like(self.pilot)
        for ids, src, dst in self.data:
            tags[dst] = net(ids).argmax(-1).flatten()[src]
        a, b = self.pilot.cpu().numpy(), tags.cpu().numpy()
        pair = np.where((a > 0) & (b > 0), b, a)
        counts = dict(words=0, single=0, compact=0, spelling=0)
        pos = 0
        for _, row in self.rows:
            for word, ref in row:
                s = slice(pos, pos+len(word))
                pos += len(word)
                if min(ref) < 0 or not max(ref):
                    continue
                counts["words"] += 1
                counts["single"] += b[s].tolist() == ref
                counts["compact"] += pair[s].tolist() == ref
                counts["spelling"] += rules(word, pair[s].tolist(), b[s].tolist()) == ref
        if pos != len(tags):
            raise ValueError("development alignment")
        return counts


def matched(rows, device):
    """Use production context windows. Each letter contributes to the loss at most once."""
    from arabic import IDS
    tokens, labels, endings = [], [], []
    for row in rows:
        ids = [IDS[c] for c in " ".join(w for w, _ in row)]
        gold = [(label, j+1 == len(w)) for w, ref in row for j, label in enumerate(ref)]
        offset = 0
        for piece, keep in windows(ids):
            target, last = [-100]*128, [False]*128
            for j in keep:
                target[j], last[j] = gold[offset]
                offset += 1
            if max(target) > 0:
                tokens.append(piece+[0]*(128-len(piece)))
                labels.append(target)
                endings.append(last)
        if offset != len(gold):
            raise ValueError("training ownership mismatch")
    return [torch.tensor(values, device=device) for values in (tokens, labels, endings)]


@torch.no_grad()
def cache_states(net, ids, unpadded):
    # Reuse the frozen encoder. Store hidden states in half precision only during fitting.
    shape = (*ids.shape, net.base.embed.embedding_dim)
    size = int(np.prod(shape))*2
    gpu = ids.is_cuda and size+3_000_000_000 < torch.cuda.mem_get_info()[0]
    target = ids.device if gpu else torch.device("cpu")
    hidden = torch.empty(shape, device=target, dtype=torch.float16)
    net.eval()
    if unpadded:
        lengths = (ids != 0).sum(1)
        hidden.zero_()
        for width in lengths.unique().tolist():
            for idx in (lengths == width).nonzero().flatten().split(256):
                h = net.encode(ids[idx, :width])
                hidden[idx.to(target), :width] = h.to(target, dtype=hidden.dtype)
    else:
        for start in range(0, len(ids), 256):
            hidden[start:start+256].copy_(net.encode(ids[start:start+256]))
    print("cached", shape, target, flush=True)
    return hidden


def fit(net, data, stats, evaluate, device):
    from arabic import tensors
    mixed = torch.cuda.is_available()
    dtype = torch.bfloat16 if mixed and torch.cuda.is_bf16_supported() else torch.float16
    single = stats["objective"] == "single"
    unpadded = single and stats["windows"] == "matched"
    phases = [(stats["windows"], {"pilot", "related"}, 5, .0005)] if single else [
        ("all", None, 4, .0015), ("adapt", {"pilot", "related"}, 5, .0005)]
    for phase, groups, epochs, lr in phases:
        if phase == "adapt":
            net.blocks.load_state_dict(torch.load(data/"attention.pt", weights_only=True, map_location=device))
        prepare = matched if unpadded else tensors
        ids, y, final = prepare(examples(data/"fit.txt", groups), device)
        stats["counts"][phase] = int(((y >= 0) & final).sum())
        hidden = cache_states(net, ids, unpadded)
        optimizer = torch.optim.AdamW(net.blocks.parameters(), lr=lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*.1)
        scaler = torch.amp.GradScaler("cuda", enabled=mixed and dtype == torch.float16)
        for epoch in range(1, epochs+1):
            start = time.monotonic()
            net.blocks.train()
            for batch in torch.randperm(len(ids), device=device).split(192):
                x = hidden[batch.to(hidden.device)].to(device, dtype=torch.float32)
                gold = y[batch]
                mask = (ids[batch] != 0)[:, None, None, :]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=dtype, enabled=mixed):
                    prediction = net.classify(F.dropout(x, p=.10), mask)
                loss = F.cross_entropy(prediction.float().transpose(1, 2), gold, reduction="none")
                loss = (loss*(1+.5*final[batch])).sum()/(gold >= 0).sum().clamp_min(1)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.blocks.parameters(), 1.)
                scaler.step(optimizer)
                scaler.update()
            schedule.step()
            evaluate(phase, epoch)
            print("seconds", round(time.monotonic()-start, 1), flush=True)
        del hidden, ids, y, final


def grouped_batches(ids, size=192):
    """Shuffle within lengths, then form batches of unpadded slices with similar total size."""
    groups = defaultdict(list)
    for i, width in enumerate((ids != 0).sum(1).tolist()):
        groups[width].append(i)
    order = []
    for width, indices in groups.items():
        order.extend((width, indices[i]) for i in torch.randperm(len(indices)).tolist())
    batches = []
    for start in range(0, len(order), size):
        parts = defaultdict(list)
        for width, i in order[start:start+size]:
            parts[width].append(i)
        batches.append([(w, torch.tensor(rows, device=ids.device)) for w, rows in parts.items()])
    for i in torch.randperm(len(batches)).tolist():
        yield batches[i]


def placement_targets(gold, pilot):
    """Imitate the pilot's bare positions while preserving supplied nonempty marks."""
    return torch.where((gold >= 0) & ((gold == 0) | (pilot == 0)), pilot, gold)


@torch.no_grad()
def teach_placement(pilot, ids, gold):
    # Never label masked context, unscored words, spaces or padding.
    placed = gold.clone()
    for parts in grouped_batches(ids):
        for width, idx in parts:
            tags = pilot(ids[idx, :width])[0].argmax(-1)
            placed[idx, :width] = placement_targets(gold[idx, :width], tags)
    return placed


def internal_targets(gold, guided, final):
    # The midpoint of a context window is not necessarily a word boundary.
    return torch.where(final, gold, guided)


def joint_loss(logits, labels, gold, mix):
    guided = F.cross_entropy(logits, labels, reduction="none")
    if not mix:
        return guided
    reference = F.cross_entropy(logits, gold, reduction="none")
    return torch.lerp(guided, reference, mix)


def conditional_loss(logits, gold):
    """Learn which mark to supply independently of the bare score."""
    labels = torch.where(gold > 0, gold-1, -100)
    return F.cross_entropy(logits[:, 1:], labels, reduction="none")


def fit_joint(net, pilot, data, stats, evaluate, device):
    ids, gold, final = matched(examples(data/"fit.txt", {"pilot", "related"}), device)
    stats["counts"]["matched"] = int(((gold >= 0) & final).sum())
    if stats["counts"]["matched"] != 400941:
        raise ValueError("unexpected training split")
    mix = .25 if stats["joint"] in ("mixed", "mixed-pilot", "conditional") else 0.
    reference = gold
    if stats["joint"] != "reference":
        labels = teach_placement(pilot, ids, gold)
        if stats["joint"] in ("internal", "mixed"):
            stats["endings_restored"] = int(((labels != gold) & final).sum())
            labels = internal_targets(gold, labels, final)
            stats["reference_fraction_internal"] = mix
        elif stats["joint"] in ("mixed-pilot", "conditional"):
            stats["reference_fraction_internal"] = mix
            stats["endings_restored"] = 0
            reference = torch.where(final, labels, gold)
        stats["placement"] = dict(added=int(((gold == 0) & (labels > 0)).sum()),
                                  removed=int(((gold > 0) & (labels == 0)).sum()))
    else:
        labels = gold
    if stats["joint"] == "conditional":
        stats["conditional"] = dict(weight=.5, marks=int((gold > 0).sum()))
    # Match the order of the training batches across objectives.
    torch.manual_seed(stats["seed"]+1)
    optimizer = torch.optim.AdamW([dict(params=net.base.parameters(), lr=.00015),
                                   dict(params=net.blocks.parameters(), lr=.0005)])
    epochs = 5
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.000015)
    for epoch in range(1, epochs+1):
        start = time.monotonic()
        net.train()
        for parts in grouped_batches(ids):
            optimizer.zero_grad(set_to_none=True)
            valid = sum((labels[idx, :width] >= 0).sum() for width, idx in parts)
            for width, idx in parts:
                x = net.encode(ids[idx, :width])
                pred = net.classify(F.dropout(x, p=.10))
                logits = pred.transpose(1, 2)
                loss = joint_loss(logits, labels[idx, :width], reference[idx, :width], mix)
                if "conditional" in stats:
                    loss = loss + stats["conditional"]["weight"] * conditional_loss(logits, gold[idx, :width])
                loss = (loss*(1+.5*final[idx, :width])).sum()/valid.clamp_min(1)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        evaluate("matched", epoch)
        print("seconds", round(time.monotonic()-start, 1), flush=True)


def main():
    objectives = {"--joint": "reference", "--joint-placement": "placement",
                  "--joint-internal": "internal", "--joint-mixed": "mixed",
                  "--joint-mixed-pilot": "mixed-pilot", "--joint-conditional": "conditional"}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("runtime", "directory", "source", "metadata"):
        parser.add_argument(name, type=Path)
    modes = parser.add_mutually_exclusive_group()
    for flag in ("--single", "--single-padded", *objectives):
        modes.add_argument(flag, dest="mode", action="store_const", const=flag)
    parser.add_argument("--seed", type=int, help="joint initialization seed, batch shuffle uses seed + 1")
    args = parser.parse_args()
    joint = args.mode in objectives
    if args.seed is not None and not joint:
        parser.error("--seed requires a joint objective")
    seed = 291231 if args.seed is None else args.seed
    objective = "single" if args.mode else "spelling"
    mode = "matched" if joint or args.mode == "--single" else "padded"
    runtime, directory, source, metadata = args.runtime, args.directory, args.source, args.metadata
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger
    from devotional import EXPECTED
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != json.loads(metadata.read_text())["sha256"]:
        raise ValueError("unexpected recurrent weights")
    pilot = directory/"pilot.gguf"
    url = ("https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/"
           "78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf")
    pilot.write_bytes(fetch(url, EXPECTED["pilot"]))
    torch.manual_seed(seed)
    torch.set_num_threads(4 if joint and not torch.cuda.is_available() else 2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = Attention(initialize(source, Tagger, IDS, LABELS), joint).to(device).eval()
    first = initialize(pilot, Tagger, IDS, LABELS).to(device).eval()
    checkpoint = net if joint else net.blocks
    dev = Development(list(records(directory/"dev.txt")), first, device)
    stats = dict(source=digest, objective=objective, windows=mode, pilot=EXPECTED["pilot"], layers=LAYERS, heads=HEADS,
                 parameters=sum(p.numel() for p in net.parameters()),
                 trainable=sum(p.numel() for p in checkpoint.parameters()), history=[], counts={})
    if joint:
        stats["joint"] = objectives[args.mode]
        stats["seed"] = seed
    weights = directory/"attention.pt"

    def evaluate(phase, epoch):
        row = dict(phase=phase, epoch=epoch, **dev.score(net))
        # In single-file mode always export a trained candidate for the native comparison.
        if (not stats["history"] or (objective == "single" and epoch == 1) or
                row[objective] > stats["history"][stats["selected"]][objective]):
            stats["selected"] = len(stats["history"])
            torch.save(checkpoint.state_dict(), weights)
        stats["history"].append(row)
        print(row, flush=True)

    evaluate("initial", 0)
    if joint:
        fit_joint(net, first, directory, stats, evaluate, device)
    else:
        fit(net, directory, stats, evaluate, device)
    net.cpu().eval()
    checkpoint.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    for dtype in ("f32", "q8_0"):
        output = directory/("attention-"+dtype+".gguf")
        export(net, output, weights, dtype)
        stats[dtype] = dict(bytes=output.stat().st_size, sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    (directory/"attention.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
