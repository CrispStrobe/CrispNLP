"""Fit contextual corrections on held-out works and select their strength on development."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_folds import predict, split_data
from standalone import inputs, records
from test_mixed import verify
from test_vowel_spelling import rules
from train_attention import conditional_loss, placement_targets

RADIUS, LETTERS, CLASSES, HIDDEN = 3, 40, 15, 96


def observations(rows, scores, device):
    from arabic import IDS
    tokens, gold, last = [], [], []
    for row in rows:
        tokens.extend([0]*RADIUS)
        for i, (word, ref) in enumerate(row):
            if i:
                tokens.append(1)
            tokens.extend(IDS[c] for c in word)
            gold.extend(ref if min(ref) >= 0 and max(ref) > 0 else [-100]*len(word))
            last.extend([False]*(len(word)-1)+[True])
    tokens.extend([0]*RADIUS)
    if scores.shape != (len(gold), CLASSES) or not np.isfinite(scores).all() or max(tokens) >= LETTERS:
        raise ValueError("unexpected context inputs")
    logits = torch.tensor(scores, device=device)
    ids = torch.tensor(tokens, device=device)
    centers, = torch.where(ids > 1)
    features = logits.new_zeros(len(ids), LETTERS+CLASSES)
    features.scatter_(1, ids[:, None], 1)
    features[centers, LETTERS:] = logits.softmax(1)
    # Pad the start AND end of every report. Three separators suffice for radius three.
    features[ids == 0] = 0
    return (features, centers, logits, torch.tensor(gold, device=device), torch.tensor(last, device=device))


def contextual(net, data, index):
    features, centers = data[:2]
    offsets = torch.arange(-RADIUS, RADIUS+1, device=index.device)
    return net(features[centers[index, None]+offsets].flatten(1))


def train(data, device):
    net = nn.Sequential(nn.Linear((2*RADIUS+1)*(LETTERS+CLASSES), HIDDEN), nn.ReLU(),
                        nn.Linear(HIDDEN, CLASSES)).to(device)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 6, eta_min=.0004)
    logits, gold, last = data[2:]
    valid, = torch.where(gold >= 0)
    history = []
    for epoch in range(6):
        total = torch.zeros((), device=device)
        for batch in valid[torch.randperm(len(valid), device=device)].split(2048):
            opt.zero_grad(set_to_none=True)
            out = logits[batch]+contextual(net, data, batch)
            cost = F.cross_entropy(out, gold[batch], reduction="none")
            cost = cost+.5*conditional_loss(out, gold[batch])
            loss = (cost*(1+.5*last[batch])).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(batch)
        schedule.step()
        history.append(float(total/len(valid)))
        print(epoch+1, history[-1], flush=True)
    return net.eval(), history


def decisions(scores, delta, choice, placement):
    # Rank just the three strongest nonempty candidates. A separate gate can add or remove a mark.
    top = np.argsort(-scores[:, 1:], axis=1, kind="stable")[:, :3]+1
    values = np.take_along_axis(scores, top, axis=1)
    change = np.take_along_axis(delta, top, axis=1)
    labels = top[np.arange(len(top)), (values+choice*change).argmax(1)]
    active = (values+placement*change).max(1) > scores[:, 0]+placement*delta[:, 0]
    return np.where(active, labels, 0), labels


def render(rows, scores, delta, choice, placement):
    from arabic import LABELS
    raw, nonempty = decisions(scores, delta, choice, placement)
    offset = exact = 0
    lines = []
    for row in rows:
        parts = []
        for word, ref in row:
            tags = raw[offset:offset+len(word)].tolist()
            offset += len(word)
            votes = tags.copy()
            if len(word) >= 2 and word[-2] != "و" and not tags[-1]:
                votes[-1] = int(nonempty[offset-1])
            tags = rules(word, tags, votes)
            parts.append("".join(c+LABELS[m] for c, m in zip(word, tags, strict=True)))
            exact += int(tags == ref and max(ref) > 0 and min(ref) >= 0)
        lines.append(" ".join(parts))
    if offset != len(scores):
        raise ValueError("unaligned scores")
    return exact, lines


def probe(binary, source, rows):
    raw = subprocess.check_output([binary, "probe-marks", source], input=inputs(rows).encode())
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, CLASSES)


def export(path, net, choice, placement):
    with path.open("w") as stream:
        print("crisp-context-rank-1", choice, placement, file=stream)
        for param in net.parameters():
            np.savetxt(stream, param.detach().cpu().numpy().reshape(1, -1), fmt="%.9g")


def guide(rows, data, folder, expected, device):
    from arabic import IDS, LABELS, Tagger
    from devotional import EXPECTED
    from adapt_recurrent import initialize
    from paired_arabic import fetch
    if expected != EXPECTED["pilot"]:
        raise ValueError("unexpected pilot")
    path = folder/"pilot.gguf"
    url = ("https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/"
           "78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf")
    if not path.exists():
        path.write_bytes(fetch(url, expected))
    verify(path, expected)
    pilot = initialize(path, Tagger, IDS, LABELS).to(device)
    tags = torch.tensor(predict(pilot, rows, device).argmax(1), device=device)
    gold = data[3]
    labels = placement_targets(gold, tags)
    return dict(pilot=expected, added=int(((gold == 0) & (labels > 0)).sum()),
                removed=int(((gold > 0) & (labels == 0)).sum())), labels


def main():
    runtime, root, folder, model, metadata, binary, target, *cache = sys.argv[1:]
    guided = "--guided" in cache
    if guided:
        cache.remove("--guided")
    if len(cache) > 1:
        raise ValueError("expected at most one development score file")
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(291241)
    torch.set_num_threads(2)
    root, folder, target = map(Path, (root, folder, target))
    info = json.loads(Path(metadata).read_text())
    verify(Path(model), info["q8_0"]["sha256"])
    folds = json.loads((folder/"folds.json").read_text())
    verify(root/"sources.json", folds["sources"])
    groups, _ = split_data(root)
    rows = [row for group in groups.values() for row in group]
    scores = np.concatenate([np.load(folder/(name+".npy")) for name in groups])
    data = observations(rows, scores, device)
    if int(((data[3] >= 0) & data[4]).sum()) != 317726:
        raise ValueError("unexpected fold coverage")
    guidance = None
    if guided:
        guidance, labels = guide(rows, data, folder, info["pilot"], device)
        data = (*data[:3], labels, data[4])
        torch.manual_seed(291241)
        print(guidance, flush=True)
    net, history = train(data, device)
    dev = list(records(root/"dev.txt"))
    scores = (np.fromfile(cache[0], dtype=np.float32).reshape(-1, CLASSES)
              if cache else probe(binary, model, dev))
    rows = [row for _, row in dev]
    with torch.no_grad():
        batch = observations(rows, scores, device)
        delta = contextual(net, batch, torch.arange(len(scores), device=device)).cpu().numpy()
    trials = []
    for choice in (0., .25, .5, 1.):
        for placement in (0., .25, .5, 1.):
            exact, _ = render(rows, scores, delta, choice, placement)
            trials.append(dict(choice=choice, placement=placement, exact=exact))
    best = max(trials, key=lambda x: x["exact"])
    target.mkdir()
    stats = dict(seed=291241, model=info["q8_0"]["sha256"], history=history, trials=trials, best=best,
                 parameters=sum(p.numel() for p in net.parameters()), files={})
    if guided:
        stats["guidance"] = guidance
    torch.save(net.state_dict(), target/"context.pt")
    for name, a, b in (("selected", best["choice"], best["placement"]), ("joint", .5, .5)):
        path = target/(name+".txt")
        export(path, net, a, b)
        stats["files"][name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(best, flush=True)
    (target/"context.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
