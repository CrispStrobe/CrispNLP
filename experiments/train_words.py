"""Cross-language sentence encoder experiments on supplied CoNLL-U words.

Use only designated fits and development sets. Store restricted models privately.
Scores diagnose the individual heads before tree and joint decoding.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import unicodedata
import zlib

import torch
from torch import nn
from torch.nn import functional as F
from sentence import Sentence

TASKS = ("pos", "edit", "features", "relation", "component", "entity")
BUCKETS = 32768


def normalize(word, lang):
    text = unicodedata.normalize("NFC", word).casefold()
    if lang == "fa":
        text = text.translate(str.maketrans("يك", "یک"))
    return text


def inputs(form, lang):
    word = normalize(form, lang)
    values = [word, word[:1], word[:2], word[:3], word[-1:], word[-2:], word[-3:],
              str(form.istitle()), str("\u200c" in form), str(min(len(word), 12))]
    return [1 + zlib.crc32(f"{j}:{v}".encode()) % (BUCKETS-1) for j, v in enumerate(values)]


def edit(form, lemma):
    # Copy the longest shared prefix, then replace the remaining suffix.
    n = 0
    for x, y in zip(form, lemma):
        if x != y:
            break
        n += 1
    return str(len(form)-n) + ":" + lemma[n:]


def sentences(path, entities=None):
    labels = None
    if entities:
        labels = iter(line.split("\t") for line in Path(entities).read_text().splitlines()
                      if line and not line.startswith("#"))
    rows = []
    through = 0
    for line in Path(path).read_text().splitlines() + [""]:
        if line.startswith("#"):
            continue
        if not line:
            if rows:
                yield rows
            rows, through = [], 0
            continue
        fields = line.split("\t")
        if "-" in fields[0]:
            through = int(fields[0].split("-")[1])
            continue
        if "." in fields[0]:
            continue
        if len(fields) != 10 or int(fields[0]) != len(rows)+1:
            raise ValueError(f"{path}: non-contiguous CoNLL-U input")
        idx, form, lemma, pos, _, feats, head, rel, _, _ = fields
        entity = None
        if labels is not None:
            word, entity = next(labels)
            if word != form:
                raise ValueError("misaligned entity annotations")
        tasks = [None if pos == "_" else pos, None if lemma == "_" else edit(form, lemma),
                 feats, None if rel == "_" else rel, str(int(idx) <= through), entity]
        rows.append((form, tasks, int(head) if head.isdigit() else -100))
    if labels is not None and next(labels, None) is not None:
        raise ValueError("unused entity annotations")


class Words(nn.Module):
    def __init__(self, sizes, width, layers, attention):
        super().__init__()
        self.encoder = Sentence(BUCKETS, width, layers, attention)
        self.heads = nn.ModuleList(nn.Linear(width, n) for n in sizes)
        self.dependent = nn.Linear(width, width)
        self.governor = nn.Linear(width, width)
        self.root = nn.Parameter(torch.zeros(1, 1, width))

    def forward(self, x):
        h = self.encoder(x)
        n, size, width = h.shape
        keys = torch.cat((self.root.expand(n, -1, -1), self.governor(h)), 1)
        arcs = self.dependent(h) @ keys.transpose(1, 2) / width**.5
        blocked = torch.eye(size, device=x.device, dtype=torch.bool)[None] | (x[:, None, :, 0] == 0)
        arcs = arcs.masked_fill(F.pad(blocked, (1, 0), value=False), -1e8)
        return [head(h) for head in self.heads] + [arcs]


def batch(rows, vocab, lang, device):
    size = max(map(len, rows))
    x, y = [], []
    for row in rows:
        xs = [inputs(form, lang) for form, _, _ in row]
        ys = [[d.get(t, -100) for d, t in zip(vocab, tags)] + [head] for _, tags, head in row]
        if any(line[-1] > len(row) for line in ys):
            raise ValueError("head outside sentence")
        x.append(xs + [[0]*10] * (size-len(xs)))
        y.append(ys + [[-100]*(len(TASKS)+1)] * (size-len(ys)))
    return torch.tensor(x, device=device), torch.tensor(y, device=device)


def key(row, lang):
    return tuple(normalize(item[0], lang) for item in row)


def groups(rows, size):
    ordered = sorted(rows, key=len)
    for start in range(0, len(rows), size):
        yield ordered[start:start+size]


@torch.no_grad()
def evaluate(model, rows, vocab, lang, device):
    model.eval()
    counts = Counter()
    for chunk in groups(rows, 32):
        x, y = batch(chunk, vocab, lang, device)
        pred = torch.stack([head.argmax(-1) for head in model(x)], -1)
        hit = (pred == y).cpu().tolist()
        for row, correct in zip(chunk, hit):
            for (_, tags, head), mask in zip(row, correct):
                available = [t is not None for t in tags] + [head != -100]
                for k, task in enumerate(TASKS + ("arc",)):
                    if available[k]:
                        counts[task + "_targets"] += 1
                        counts[task] += mask[k]
                if all(available[:3]) and tags[0] not in ("PUNCT", "SYM"):
                    counts["joint_targets"] += 1
                    counts["joint"] += all(mask[:3])
                if available[3] and available[-1]:
                    counts["labeled_arc_targets"] += 1
                    counts["labeled_arc"] += mask[3] and mask[-1]
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lang", choices=["ar", "he", "grc", "la", "fa"])
    parser.add_argument("fit")
    parser.add_argument("dev")
    parser.add_argument("out", type=Path)
    parser.add_argument("--biose", nargs=2)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--attention", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="fit sentence limit for smoke tests only")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(291226)
    rng = random.Random(291226)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, dev = (list(sentences(p, b)) for p, b in zip([args.fit, args.dev], args.biose or [None, None]))
    held = {key(row, args.lang) for row in dev}
    fit = [r for r in train if key(r, args.lang) not in held]
    excluded = len(train)-len(fit)
    rng.shuffle(fit)
    if args.limit:
        fit = fit[:args.limit]
    if not fit or not dev:
        raise ValueError("empty split")
    vocab = []
    for i, task in enumerate(TASKS):
        count = Counter(tags[i] for s in fit for _, tags, _ in s if tags[i] is not None)
        vocab.append({v: j for j, (v, _) in enumerate(count.most_common(2048))})
    model = Words([max(1, len(v)) for v in vocab], args.width, args.layers, args.attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    batches = list(groups(fit, 32))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0002)
    args.out.mkdir(parents=True, exist_ok=True)
    stats = dict(language=args.lang, parameters=sum(p.numel() for p in model.parameters()),
                 fit=len(fit), excluded=excluded, dev=len(dev), limit=args.limit, history=[])
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(batches)
        for chunk in batches:
            x, y = batch(chunk, vocab, args.lang, device)
            optimizer.zero_grad(set_to_none=True)
            loss = 0
            for k, logits in enumerate(model(x)):
                labels = y[:, :, k]
                loss += F.cross_entropy(logits.transpose(1, 2), labels, reduction="sum") / (labels >= 0).sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        metrics = evaluate(model, dev, vocab, args.lang, device)
        stats["history"].append(metrics)
        print(args.lang, epoch, metrics, flush=True)
        if metrics["joint"] > best:
            best = metrics["joint"]
            stats["selected_epoch"] = epoch
            torch.save(dict(state=model.state_dict(), vocab=vocab, lang=args.lang, width=args.width,
                            layers=args.layers, attention=args.attention), args.out / "words.pt")
        (args.out / "words.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
