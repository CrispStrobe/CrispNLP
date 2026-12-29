"""Fit just the bare-letter logit to the pilot's placement on screened training words."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from adapt_recurrent import initialize
from evaluate_recurrent import PANELS, paired
from probe_recurrent import compare, native
from standalone import inputs, records
from train_attention import grouped_batches, matched
from train_standalone import examples


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def extract(net, pilot, ids, valid):
    # The dense projection is linear. Keep its outputs for a convex binary fit.
    width = net.embed.embedding_dim
    count = int(valid.sum())
    features = torch.empty(count, width, device=ids.device)
    competitor, bare = features.new_empty(count), features.new_empty(count)
    offset = 0
    for parts in grouped_batches(ids):
        for length, idx in parts:
            x, keep = ids[idx, :length], valid[idx, :length]
            state = net.embed(x)
            for layer in net.rnn:
                left, right = layer(state)[0].chunk(2, dim=-1)
                state = left+right
            dense = net.dense(state[keep])
            piece = slice(offset, offset+len(dense))
            features[piece] = dense
            competitor[piece] = net.heads[0](dense)[:, 1:].amax(1)
            bare[piece] = pilot(x)[0][keep].argmax(1) == 0
            offset += len(dense)
    if offset != count:
        raise ValueError("missed training positions")
    return features, competitor, bare


def fit(net, pilot, data):
    ids, gold, final = matched(examples(data/"fit.txt", {"pilot", "related"}), net.embed.weight.device)
    words = int(((gold >= 0) & final).sum())
    if words != 400941:
        raise ValueError("unexpected training split")
    x, other, bare = extract(net, pilot, ids, gold >= 0)
    head = net.heads[0]
    start = head.weight[0].detach().clone()
    weight = start.clone().requires_grad_()
    bias = head.bias[0].detach().clone().requires_grad_()
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=80, line_search_fn="strong_wolfe")

    def margin():
        return x.mv(weight)+bias-other

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(margin(), bare)+.001*(weight-start).square().sum()
        loss.backward()
        return loss

    def errors():
        return int(((margin() >= 0) != bare.bool()).sum())

    initial = errors()
    optimizer.step(closure)
    with torch.no_grad():
        if not torch.isfinite(margin()).all():
            raise ValueError("nonfinite placement scores")
        head.weight[0].copy_(weight)
        head.bias[0].copy_(bias)
    return dict(words=words, positions=len(x), teacher_bare=int(bare.sum()), trainable=len(weight)+1,
                disagreement_before=initial, disagreement_after=errors())


def export(net, source, target, dtype):
    from arabic import IDS, LABELS, LETTERS, convert, write_tensors
    writer = convert.Writer(str(target), dtype)
    writer.header(name="CrispTashkeel Arabic placement experiment", author="CrispStrobe",
                  licence="CC-BY-4.0", url="https://github.com/CrispStrobe/CrispNLP", language="ar",
                  source=source, **{"rnn.kind": "lstm", "rnn.layers": 2, "rnn.merge": "sum"},
                  window=128, overlap=64, unknown_id=0)
    writer.characters(IDS | {"ٱ": IDS["ا"]}, set(range(0x64b, 0x653)) | {0x670, 0x640})
    writer.heads([("marks", LABELS, LETTERS + "ٱ")])
    write_tensors(writer, net, ["marks"])


def verify_tensors(source, target):
    # Reject any requantization drift outside the single fitted row and bias.
    a, b = [gguf.GGUFReader(str(p)) for p in (source, target)]
    for old, new in zip(a.tensors, b.tensors, strict=True):
        if old.name != new.name or old.tensor_type != new.tensor_type or old.data.shape != new.data.shape:
            raise ValueError("GGUF layout changed")
        start = int(old.name in ("head.marks.weight", "head.marks.bias"))
        if not np.array_equal(old.data[start:], new.data[start:]):
            raise ValueError("unexpected tensor change in "+old.name)
    return len(a.tensors)


def main():
    runtime, directory, compact, library, binary, output = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger, tensors
    from devotional import EXPECTED
    data, root, out = map(Path, (directory, compact, output))
    out.mkdir(exist_ok=True, parents=True)
    source, pilot = root/"reviser.gguf", root/"pilot.gguf"
    stats = dict(source=digest(source), pilot=digest(pilot))
    if (stats["source"] != json.loads((root/"neural.json").read_text())["sha256"]
            or stats["pilot"] != EXPECTED["pilot"]):
        raise ValueError("wrong source models")
    torch.manual_seed(291233)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2 if device == "cuda" else 4)
    model, teacher = [initialize(path, Tagger, IDS, LABELS).to(device).eval() for path in (source, pilot)]
    stats["fit"] = fit(model, teacher, data)
    print(stats["fit"], flush=True)
    target = out/"bare-q8_0.gguf"
    weights = data/"bare.pt"
    torch.save(model.cpu().state_dict(), weights)
    full = data/"bare-f32.gguf"
    export(model, weights, full, "f32")
    export(model, weights, target, "q8_0")
    stats["f32"] = dict(sha256=digest(full), bytes=full.stat().st_size)
    stats["tensors"] = verify_tensors(source, target)
    stats["q8_0"] = dict(sha256=digest(target), bytes=target.stat().st_size)
    x, gold, final = tensors(examples(data/"dev.txt", None), "cpu")
    lib = ctypes.CDLL(str(Path(library).resolve()))
    before, after = [native(lib, p, x.numpy(), len(LABELS)) for p in (source, target)]
    if not np.array_equal(before[:, :, 1:], after[:, :, 1:]):
        raise ValueError("native vowel scores changed")
    with torch.no_grad():
        expected = torch.cat([model(piece)[0] for piece in x.split(64)]).numpy()
    floating = native(lib, full, x.numpy(), len(LABELS))
    stats["export"] = compare(expected, floating, gold.numpy(), final.numpy())
    stats["quantization"] = compare(floating, after, gold.numpy(), final.numpy())
    print(stats["export"], stats["quantization"], flush=True)
    if stats["export"]["max_abs"] >= .005:
        raise ValueError("native placement export mismatch")
    stats["panels"] = {}
    for panel in ("dev", *PANELS):
        rows = list(records(data/(panel+".txt")))
        bare = inputs(rows)
        old, new = [subprocess.check_output([binary, "--base", path], input=bare, text=True)
                    for path in (source, target)]
        stats["panels"][panel] = paired(rows, old.splitlines(), new.splitlines())
    (out/"bare.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
