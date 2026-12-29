"""Generate out-of-work predictions for a compact Arabic context scorer."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from standalone import records
from standalone_data import novel_spans
from train_attention import windows


def split_data(root):
    # fit.txt has role tags only. prepare_data writes each related source contiguously.
    sources = json.loads((root/"sources.json").read_text())
    stream = iter(records(root/"fit.txt"))
    groups = defaultdict(list)
    for name, info in sources.items():
        role = info.get("role", name)
        if role not in ("related", "pilot"):
            continue
        for _ in range(info["rows"]):
            actual, row = next(stream)
            if actual != role:
                raise ValueError("unexpected training order")
            if role == "related":
                groups[name.split("/")[0]].append(row)
    if set(groups) != {"al-kulayni", "al-tusi"}:
        raise ValueError("unexpected related sources")
    return groups, stream


def screened(rows, protected, counts):
    from arabic import keys
    for row in rows:
        if keys(row) & protected:
            counts["cut"] += 1
            keep = novel_spans(row, protected)
        else:
            keep = [row]
        for piece in keep:
            if keys(piece) & protected:
                raise ValueError("overlap in proxy training")
            count = sum(min(ref) >= 0 and max(ref) > 0 for _, ref in piece)
            if count:
                counts["words"] += count
                counts["pieces"] += 1
                yield [(w, d if min(d) >= 0 and max(d) > 0 else [-100]*len(w)) for w, d in piece]


def fit(model, rows, epochs, lr, device):
    from arabic import tensors
    ids, labels, final = tensors(rows, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr*.1)
    model.train()
    for epoch in range(epochs):
        for index in torch.randperm(len(ids), device=device).split(192):
            optimizer.zero_grad(set_to_none=True)
            logits = model(ids[index])[0]
            target = labels[index]
            cost = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
            loss = (cost*(1+.5*final[index])).sum()/(target >= 0).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        print(epoch+1, float(loss.detach()), flush=True)


@torch.no_grad()
def predict(model, rows, device):
    from arabic import IDS, LABELS
    buckets = defaultdict(list)
    size = 0
    for row in rows:
        ids = [IDS[c] for c in " ".join(w for w, _ in row)]
        for piece, keep in windows(ids):
            buckets[len(piece)].append((piece, keep, size))
            size += len(keep)
    scores = np.full((size, len(LABELS)), np.nan, np.float32)
    model.eval()
    for batch in buckets.values():
        for start in range(0, len(batch), 256):
            part = batch[start:start+256]
            ids = torch.tensor([a for a, _, _ in part], device=device)
            for logits, (_, keep, offset) in zip(model(ids)[0].cpu().numpy(), part, strict=True):
                scores[offset:offset+len(keep)] = logits[keep]
    if not np.isfinite(scores).all() or size != sum(len(w) for row in rows for w, _ in row):
        raise ValueError("incomplete score stream")
    return scores


def main():
    runtime, root, target = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    from arabic import keys, IDS, LABELS, Tagger
    target.mkdir()
    torch.manual_seed(291240)
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups, stream = split_data(root)
    protected = {name: {s for row in rows for s in keys(row)} for name, rows in groups.items()}
    common = Counter()

    def hadith():
        for role, row in stream:
            if role != "hadith":
                raise ValueError("unexpected pretraining input")
            yield row
            if common["words"] >= 350000:
                break

    rows = list(screened(hadith(), set.union(*protected.values()), common))
    print("shared", common, flush=True)

    def network():
        return Tagger(len(IDS)+1, 192, [len(LABELS)], .18).to(device)

    warm = network()
    fit(warm, rows, 8, .003, device)
    del rows
    stats = dict(sources=hashlib.sha256((root/"sources.json").read_bytes()).hexdigest(),
                 seed=291240, shared=common, folds={})
    for name, held in groups.items():
        other, = set(groups)-{name}
        train = Counter()
        model = network()
        model.load_state_dict(warm.state_dict())
        examples = list(screened(groups[other], protected[name], train))
        print("holding out", name, train, flush=True)
        fit(model, examples, 6, .001, device)
        scores = predict(model, held, device)
        np.save(target/(name+".npy"), scores)
        stats["folds"][name] = dict(trained_on=other, train=train, reports=len(held), letters=len(scores),
                                    scored=sum(min(d) >= 0 and max(d) > 0 for row in held for _, d in row))
    (target/"folds.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
