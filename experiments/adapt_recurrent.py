"""Fine-tune a pinned Q8 recurrent model on the screened pilot and related books."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import gguf
import numpy as np
import torch
from torch.nn import functional as F

from train_standalone import examples, measure
from paired_arabic import fetch


def initialize(path, tagger, ids, labels, *, attention=None):
    # Inverse of common.write_tensors in the pinned runtime. The exporter folds the two
    # bias vectors into bx and stores the recurrent matrix with hidden units as rows.
    tensors = {}
    for value in gguf.GGUFReader(str(path)).tensors:
        a = value.data
        if value.tensor_type == gguf.GGMLQuantizationType.Q8_0:
            a = gguf.quants.dequantize(a, value.tensor_type)
        elif value.tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(f"unsupported tensor {value.name}")
        tensors[value.name] = torch.from_numpy(np.array(a, copy=True))
    width = tensors["embed.weight"].shape[1]
    model = tagger(len(ids)+1, width, [len(labels)], .15)
    state = {"embed.weight": tensors.pop("embed.weight")}
    for layer in range(len(model.rnn)):
        for direction, suffix in (("fwd", ""), ("bwd", "_reverse")):
            prefix = f"rnn.{layer}.{direction}."
            for param, key in (("weight_ih", "wx"), ("weight_hh", "wh"), ("bias_ih", "bx")):
                value = tensors.pop(prefix + key)
                state[f"rnn.{layer}.{param}_l0{suffix}"] = value.T.contiguous() if key == "wh" else value
            state[f"rnn.{layer}.bias_hh_l0{suffix}"] = torch.zeros(4*width)
    for param in ("weight", "bias"):
        state["dense."+param] = tensors.pop("dense."+param)
        state["heads.0."+param] = tensors.pop("head.marks."+param)
    if attention is not None:
        for name in list(tensors):
            if name.startswith("attn."):
                attention[name[5:]] = tensors.pop(name)
    if tensors:
        raise ValueError("unrecognized tensors")
    model.load_state_dict(state, strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("positive epoch count required")
    root = args.data
    sys.path.insert(0, str(args.runtime / "tools/diacritics/train"))
    from arabic import IDS, LABELS, Tagger, tensors, write
    from devotional import EXPECTED
    base = root/"pilot.gguf"
    if not base.exists():
        url = ("https://huggingface.co/cstr/CrispTashkeel-GGUF/resolve/"
               "78e7ed684af9add2dd2b4f2e60e8e5fd0ca88d77/arabic-q8_0.gguf")
        base.write_bytes(fetch(url, EXPECTED["pilot"]))
    digest = hashlib.sha256(base.read_bytes()).hexdigest()
    if digest != EXPECTED["pilot"]:
        raise ValueError("unexpected pilot revision")
    torch.manual_seed(291229)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = initialize(base, Tagger, IDS, LABELS).to(device)
    dev = tensors(examples(root/"dev.txt", None), device)
    train = tensors(examples(root/"fit.txt", {"related", "pilot"}), device)
    stats = dict(pilot_sha256=digest, width=model.embed.embedding_dim, windows=len(train[0]),
                 marked_words=int(((train[1] >= 0) & train[2]).sum()), history=[])
    if stats["marked_words"] != 400941:
        raise ValueError("training split changed")
    path = root/"adapted.pt"
    log = root/"adapted.json"
    best = -1
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00012)
    for epoch in range(args.epochs+1):
        start = time.monotonic()
        if epoch:
            model.train()
            for batch in torch.randperm(len(train[0]), device=device).split(96):
                x, y, final = [v[batch] for v in train]
                optimizer.zero_grad(set_to_none=True)
                scores = model(x)[0]
                loss = F.cross_entropy(scores.transpose(1, 2), y, reduction="none")
                loss = (loss * (1+.5*final)).sum() / (y >= 0).sum().clamp_min(1)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
            schedule.step()
        result = dict(epoch=epoch, **measure(model, dev))
        print(result, round(time.monotonic()-start, 1), flush=True)
        stats["history"].append(result)
        if result["exact"] > best:
            best = result["exact"]
            stats["selected"] = epoch
            torch.save(model.state_dict(), path)
        log.write_text(json.dumps(stats, indent=2)+"\n")
    model.cpu().load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    artifact = root/"adapted.gguf"
    write(model, str(artifact), path, "q8_0")
    stats.update(sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(), bytes=artifact.stat().st_size)
    log.write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
