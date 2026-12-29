"""Fit domain-specific Arabic vowels from the MIT Ichkil 0.3.0 initialization."""
import argparse
import copy
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ichkil_model import DIGESTS, ROOT, Ichkil, original, segments
from paired_arabic import fetch
from probe_recurrent import native
from train_standalone import examples


def sequences(model, rows, width):
    for row in rows:
        ids, labels, final = [], [], []
        for word, ref in row:
            if ids:
                ids.append(model.ids[" "])
                labels.append(-100)
                final.append(False)
            ids.extend(model.ids[c] for c in word)
            labels.extend(model.from_gold[d] if d >= 0 else -100 for d in ref)
            final.extend([False]*(len(word)-1)+[True])
        for a, b in segments(ids, width, model.ids[" "]):
            if max(labels[a:b]) > 0:
                yield (torch.tensor(ids[a:b]), torch.tensor(labels[a:b]), torch.tensor(final[a:b]))


def batches(samples, device, shuffle=False):
    sizes = [len(item[0]) for item in samples]
    order = torch.randperm(len(samples)).tolist() if shuffle else range(len(samples))
    order = sorted(order, key=lambda i: sizes[i])
    groups = []
    end = len(order)
    while end:
        start = max(0, end-max(1, min(160, 6144//sizes[order[end-1]])))
        groups.append(order[start:end])
        end = start
    for i in torch.randperm(len(groups)).tolist() if shuffle else range(len(groups)):
        indices = groups[i]
        ids, gold, last = (pad_sequence(values, batch_first=True, padding_value=pad).to(device)
                           for values, pad in zip(zip(*(samples[i] for i in indices)), (0, -100, False), strict=True))
        yield ids, gold, last, torch.tensor([sizes[j] for j in indices])


@torch.no_grad()
def probe(model, lib, path, samples):
    # Compare both unpadded and length-masked batches against the C++ backend.
    pieces = [next(s[0][:n] for s in samples if len(s[0]) >= n) for n in (17, 91, 157)]
    packed = model(pad_sequence(pieces, batch_first=True), torch.tensor(list(map(len, pieces))))
    dims, diffs, masks = [], [], []
    for i, ids in enumerate(pieces):
        actual = native(lib, path, ids[None].numpy(), 16)[0]
        expected = model(ids[None])[0].numpy()
        dims.append(len(ids))
        diffs.append(np.abs(expected-actual))
        masks.append(np.abs(expected-packed[i, :len(ids)].numpy()))
    err = np.concatenate(diffs)
    result = dict(letters=sum(dims), max_abs=float(err.max()), mean_abs=float(err.mean()),
                  packed_max_abs=float(np.concatenate(masks).max()))
    if not max(result["max_abs"], result["packed_max_abs"]) < .005:
        raise ValueError(f"unexpected implementation difference {result}")
    return result


@torch.no_grad()
def evaluate(model, dev, device):
    model.eval()
    total = exact = 0
    lookup = torch.tensor(model.to_gold, device=device)
    for ids, gold, last, lengths in batches(dev, device):
        valid = gold >= 0
        pred = model(ids, lengths).argmax(-1)
        wrong = valid & (lookup[pred] != lookup[gold.clamp_min(0)])
        # Only scored words have end flags in this compressed stream.
        boundaries = (valid & last).flatten()
        word = boundaries.long().cumsum(0)-boundaries.long()
        n = int(boundaries.sum())
        total += n
        exact += n-int(word[wrong.flatten()].unique().numel())
    if total != 7282:
        raise ValueError("unexpected dev coverage")
    return exact


def cost(logits, ref, gold, final):
    # Preserve the teacher's placement policy. Use supplied marks for vowel choice.
    prior = ref.argmax(-1)
    target = torch.where((prior < 2) | (gold < 2), prior, gold)
    ce = F.cross_entropy(logits, target, reduction="none")
    kl = F.kl_div((logits/2).log_softmax(-1), (ref/2).softmax(-1), reduction="none").sum(-1)
    return ((ce+2*kl)*(1+.5*final)).mean()


@torch.no_grad()
def frozen_features(model, samples, device):
    values = []
    for ids, gold, last, lengths in batches(samples, device):
        valid = gold >= 0
        values.append((model.features(ids, lengths)[valid], gold[valid], last[valid]))
    return tuple(torch.cat(items) for items in zip(*values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "library", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--head", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(291246)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = original(Path("."), "f32")
    model = Ichkil(source).eval()
    lib = ctypes.CDLL(str(args.library.resolve()))
    dev = list(sequences(model, examples(args.data/"dev.txt", None), model.config["window"]))
    result = dict(source=DIGESTS["f32"], sources=hashlib.sha256((args.data/"sources.json").read_bytes()).hexdigest(),
                  seed=291246, head=args.head, probe=probe(model, lib, source, dev))
    print("verified", result, flush=True)
    samples = list(sequences(model, examples(args.data/"fit.txt", {"pilot", "related"}), 192))
    result["words"] = sum(int(((gold >= 0) & last).sum()) for _, gold, last in samples)
    if result["words"] != 400941:
        raise ValueError("unexpected adaptation coverage")
    result["segments"] = len(samples)
    model.to(device)
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    result["history"] = [evaluate(model, dev, device)]
    print("original", result["history"][0], device, flush=True)
    args.target.mkdir()
    notice = fetch(ROOT+"LICENSE", "fb11861d5f487c3630478d3707248bac5ef96968709261f8d123b65a09ce8ccb")
    (args.target/"ICHKIL-LICENSE").write_bytes(notice)
    if args.head:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
        x, y, final = frozen_features(model, samples, device)
        ref = teacher.head.marks(x)
        epochs, lr = 6, .001
    else:
        epochs, lr = 4, .00006
    params = [p for p in model.parameters() if p.requires_grad]
    result["trainable"] = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr*.1)
    path = args.target/"adapted.pt"
    for epoch in range(1, epochs+1):
        model.train()
        if args.head:
            iterator = torch.randperm(len(y), device=device).split(4096)
        else:
            iterator = batches(samples, device, shuffle=True)
        for batch in iterator:
            opt.zero_grad(set_to_none=True)
            if args.head:
                loss = cost(model.head.marks(x[batch]), ref[batch], y[batch], final[batch])
            else:
                ids, gold, last, lengths = batch
                valid = gold >= 0
                anchor = teacher(ids, lengths)[valid]
                loss = cost(model(ids, lengths)[valid], anchor, gold[valid], last[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        exact = evaluate(model, dev, device)
        if epoch == 1 or exact > max(result["history"][1:]):
            result["selected"] = epoch
            torch.save(model.state_dict(), path)
        result["history"].append(exact)
        print(epoch, exact, flush=True)
    model.cpu().eval().load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    for kind in ("f32", "q8_0"):
        out = args.target/f"adapted-{kind}.gguf"
        model.export(out, path, kind)
        result[kind] = dict(sha256=hashlib.sha256(out.read_bytes()).hexdigest(), bytes=out.stat().st_size)
        if kind == "f32":
            result["export"] = probe(model, lib, out, dev)
    (args.target/"adapted.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
