"""Fit an edition embedding on a pointed sample and fold it into a standalone GRU."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
import torch
from torch.nn import functional as F

from standalone import records
from train_source_gru import SourceGRU, TARGET, WIDTH, windows
from train_beam_context import digest

SEED, STEPS = 311247, 12


def load_reader(folder):
    from arabic import IDS
    model = SourceGRU(len(IDS)+1)
    model.load_state_dict(torch.load(folder/"gru.pt", map_location="cpu", weights_only=True))
    model.requires_grad_(False).eval()
    meta = json.loads((folder/"gru-fit.json").read_text())
    path = folder/"gru-probe.npz"
    if digest(path) != meta["probe"]:
        raise ValueError("wrong GRU probe")
    with np.load(path) as probe:
        ids = torch.from_numpy(probe["ids"])
        delta = np.abs(model(ids, ids.new_full((len(ids),), TARGET)).numpy()-probe["scores"])
    if not np.isfinite(delta).all() or delta.max() > .002:
        raise ValueError("GRU checkpoint disagrees with reference scores")
    return model


def examples(rows):
    from arabic import IDS
    samples = []
    words = 0
    for _, row in rows:
        ids = [IDS[c] for c in " ".join(w for w, _ in row)]
        gold = []
        for word, tags in row:
            valid = min(tags) >= 0 and max(tags) > 0
            words += int(valid)
            gold.extend((t if valid else -100, int(i+1 < len(word))) for i, t in enumerate(tags))
        pos = 0
        for seq, keep in windows(ids):
            # Each overlapping window owns its midpoint slice. Ignore spaces and padding.
            batch = torch.full((3, 128), 0, dtype=torch.long)
            batch[0, :len(seq)] = torch.tensor(seq)
            batch[1].fill_(-100)
            for k in keep:
                batch[1, k], batch[2, k] = gold[pos]
                pos += 1
            if (batch[1] >= 0).any():
                samples.append(batch)
        if pos != len(gold):
            raise ValueError("window coverage")
    if not samples:
        raise ValueError("need a pointed sample")
    return torch.stack(samples), words


def fit(base, rows, out):
    samples, words = examples(rows)
    model = deepcopy(base)
    # Only the target source row and character lookup table can move.
    source = model.source.weight.requires_grad_(True)
    letters = model.embed.weight.requires_grad_(True)
    opt = torch.optim.Adam([dict(params=[source], lr=.012), dict(params=[letters], lr=.004)])
    generator = torch.Generator().manual_seed(SEED)
    order = []
    losses = []
    size = min(len(samples), 32)
    for step in range(STEPS):
        if len(order) < size:
            order.extend(torch.randperm(len(samples), generator=generator).tolist())
        batch, order = order[:size], order[size:]
        ids, targets, internal = samples[batch].unbind(1)
        opt.zero_grad(set_to_none=True)
        scores = model(ids, ids.new_full((size,), TARGET))
        active = targets >= 0
        y = targets[active]
        x = scores[active]
        loss = F.cross_entropy(x, y)
        # Encourage choosing the right mark separately from predicting its presence.
        marked = (y > 0) & internal[active].bool()
        if marked.any():
            loss = loss + .75*F.cross_entropy(x[marked, 1:], y[marked]-1)
        loss = loss + .003*(source-base.source.weight).square().sum()
        loss = loss + .004*(letters-base.embed.weight).square().sum()
        if not torch.isfinite(loss):
            raise ValueError("nonfinite training loss")
        losses.append(float(loss.detach()))
        loss.backward()
        opt.step()
    model.requires_grad_(False)
    ds, dl = source-base.source.weight, letters-base.embed.weight
    if torch.count_nonzero(ds[:TARGET]) or not torch.isfinite(dl).all() or not torch.isfinite(ds).all():
        raise ValueError("invalid embedding update")
    out.mkdir(exist_ok=True, parents=True)
    state = out/"gru.pt"
    torch.save(model.state_dict(), state)
    path = out/"gru-q8_0.gguf"
    model.export(path, state, "q8_0")
    info = dict(seed=SEED, steps=STEPS, words=words, reports=len(rows), windows=len(samples),
                letters=int((samples[:, 1] >= 0).sum()), loss=losses,
                source_norm=float(ds.norm()), letter_norm=float(dl.norm()),
                dimension=WIDTH, changed_rows=int(dl.any(1).sum()),
                model=digest(path), bytes=path.stat().st_size)
    (out/"embedding.json").write_text(json.dumps(info, indent=2)+"\n")
    return model, info


def pointed_reports(path):
    from arabic import LABELS, words
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = list(words(line))
        if not row or any(t < 0 or t >= len(LABELS) for _, tags in row for t in tags):
            raise ValueError("invalid pointed report")
        expected = " ".join("".join(c+LABELS[t] for c, t in zip(w, ts, strict=True)) for w, ts in row)
        actual = " ".join(line.split()).replace("ٱ", "ا")
        if unicodedata.normalize("NFC", actual) != unicodedata.normalize("NFC", expected):
            raise ValueError("supply normalized, space-separated Arabic words")
        yield "edition", row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "folder", "sample", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--pointed", action="store_true", help="read normalized pointed Arabic reports")
    args = parser.parse_args()
    if args.folder.resolve() == args.out.resolve():
        parser.error("use a separate output directory")
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    rows = (pointed_reports if args.pointed else records)(args.sample)
    fit(load_reader(args.folder), list(rows), args.out)
