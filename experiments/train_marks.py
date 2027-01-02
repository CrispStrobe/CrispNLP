"""Development-selected Arabic vocalization experiment on the frozen pilot splits."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F
from sentence import Sentence
from paired_arabic import panel

WINDOW = 176


class Marks(nn.Module):
    def __init__(self, width, vocab, labels, attention):
        super().__init__()
        self.encoder = Sentence(vocab, width, attention=attention)
        self.internal = nn.Linear(width, labels)
        self.ending = nn.Linear(width, labels)

    def forward(self, x, final):
        h = self.encoder(x)
        return torch.where(final.unsqueeze(-1), self.ending(h), self.internal(h))


def batches(rows, lex, ids):
    # The dictionary flag encodes membership only. Never look up a vocalized input.
    for row in rows:
        x, y, end = [], [], []
        for word, labels in row:
            if len(word) > WINDOW:
                raise ValueError("word exceeds window")
            if x and len(x) + 1 + len(word) > WINDOW:
                yield x, y, end
                x, y, end = [], [], []
            if x:
                x.append(ids[" "])
                y.append(-100)
                end.append(False)
            offset = len(ids) if word in lex else 0
            x.extend(ids[c] + offset for c in word)
            y.extend(labels if min(labels) >= 0 and max(labels) > 0 else [-100] * len(word))
            end.extend([False] * (len(word)-1) + [True])
        if x:
            yield x, y, end


def tensors(rows, lex, ids, device):
    samples = list(batches(rows, lex, ids))
    return [torch.tensor([a + [pad] * (WINDOW - len(a)) for a in values], device=device)
            for values, pad in zip(zip(*samples), [0, -100, False], strict=True)]


@torch.no_grad()
def score(model, data):
    x, y, end = data
    model.eval()
    pred = torch.cat([model(a, b).argmax(-1) for a, b in zip(x.split(128), end.split(128))])
    # Each word is wholly labelled or wholly masked, and fits in a window.
    valid = y >= 0
    wrong = (pred != y) & valid
    word = (end.flatten().long().cumsum(0) - end.flatten().long())
    def errors(mask):
        return int(torch.unique(word[mask.flatten()]).numel())
    words = int((valid & end).sum())
    return dict(words=words, exact=words-errors(wrong), internal=words-errors(wrong & ~end),
                marked_letters=int((y > 0).sum()), letters_matched=int(((pred == y) & (y > 0)).sum()),
                supplied_endings=int(((y > 0) & end).sum()),
                endings_matched=int(((pred == y) & (y > 0) & end).sum()))


def export(model, out, ids, labels, lex, kind="f32"):
    import gguf
    filename = "marks.gguf" if kind == "f32" else f"marks-{kind}.gguf"
    writer = gguf.GGUFWriter(str(out / filename), "crispnlp-marks")
    writer.add_uint32("marks.window", WINDOW)
    writer.add_string("marks.alphabet", "".join(ids))
    writer.add_array("marks.labels", labels)
    if lex:
        writer.add_array("marks.lexicon", sorted(lex))
    for name, value in model.state_dict().items():
        data = value.cpu().numpy()
        if data.ndim == 2 and kind == "q8" and data.shape[1] % 32 == 0:
            dtype = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(name, gguf.quants.quantize(data, dtype), raw_dtype=dtype)
        else:
            writer.add_tensor(name, data.astype("float16") if kind == "f16" and data.ndim == 2 else data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--attention", type=int, choices=range(3), default=2)
    parser.add_argument("--lexicon", action="store_true")
    args = parser.parse_args()
    if args.width % 4 or not 4 <= args.width <= 1024 or args.epochs < 1:
        parser.error("width must be a multiple of four from 4 to 1024 and epochs must be positive")
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import prepare, IDS, LABELS, words
    torch.set_num_threads(3)
    torch.manual_seed(291226)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    cache = Path("arabic-cache")
    groups, counts = prepare(cache)
    frozen = args.runtime / "docs/validation/nlp/vowels/train.json"
    if counts != json.loads(frozen.read_text())["counts"]:
        raise ValueError("pilot split changed")
    lex = set()
    if args.lexicon:
        from folio import lexicon
        for alternatives in lexicon("ar").values():
            for _, form in alternatives:
                parts = list(words(form))
                if len(parts) == 1:
                    lex.add(parts[0][0])
    def data(role):
        return tensors([row for split, rows in groups.values() if split == role for row in rows], lex, IDS, device)
    train, dev = data("train"), data("dev")
    model = Marks(args.width, 2*len(IDS)+1, len(LABELS), args.attention).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00012)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stats = dict(width=args.width, attention=args.attention, lexical_forms=len(lex), device=device,
                 parameters=sum(p.numel() for p in model.parameters()), history=[])
    print(stats, flush=True)
    best = -1
    for epoch in range(1, args.epochs+1):
        model.train()
        for i in torch.randperm(len(train[0]), device=device).split(96):
            x, y, end = (t[i] for t in train)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, end)
            loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="sum") / (y >= 0).sum().clamp_min(1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        result = score(model, dev)
        stats["history"].append(result)
        print(epoch, result, flush=True)
        if result["exact"] > best:
            best = result["exact"]
            stats["selected_epoch"] = epoch
            torch.save(model.state_dict(), out / "marks.pt")
        (out / "development.json").write_text(json.dumps(stats, indent=2) + "\n")
    model.load_state_dict(torch.load(out / "marks.pt", weights_only=True))
    works = {}
    for book, _, _, row in panel(cache):
        works.setdefault(book, []).append(row)
    stats["works"] = {name: score(model, tensors(rows, lex, IDS, device)) for name, rows in works.items()}
    stats["total"] = sum((Counter(r) for r in stats["works"].values()), Counter())
    if stats["total"]["words"] != 6388 or sum(map(len, works.values())) != 66:
        raise ValueError("panel changed")
    print(stats["total"], flush=True)
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    model.cpu().eval()
    export(model, out, IDS, LABELS, lex)
    x, _, end = (t[:1].cpu() for t in dev)
    with torch.no_grad():
        scores = model(x, end)[0]
    with (out / "probe.tsv").open("w") as stream:
        for i, flag, logits in zip(x[0], end[0], scores):
            print(int(i), int(flag), *logits.tolist(), sep="\t", file=stream)


if __name__ == "__main__":
    main()
