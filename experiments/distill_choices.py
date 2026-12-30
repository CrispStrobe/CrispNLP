"""Teach vowel choices while retaining the original student's probability of no mark."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import sys

import torch
from torch.nn import functional as F

from average_attention import load_model
from ichkil_model import DIGESTS, Ichkil, original
from standalone import records
from test_attention import export_precision
from test_mixed import verify
from train_attention import Development, export, grouped_batches, matched
from train_standalone import examples


def choices(old, ref, index, gold):
    """The teacher controls only relative probabilities within the fourteen marks."""
    prior = old.softmax(-1)
    use = (old.argmax(-1) > 0) & (ref.argmax(-1) >= 2) & (gold >= 0)
    marks = ref.index_select(-1, index).softmax(-1)
    # Mix in a supplied mark only where the two models agree on placement.
    supplied = F.one_hot((gold-1).clamp_min(0), 14).float()
    marks = torch.where((gold > 0).unsqueeze(-1), .75*marks+.25*supplied, marks)
    mass = prior[..., 1:].sum(-1, keepdim=True)
    target = torch.cat((prior[..., :1], marks*mass), -1)
    return torch.where(use.unsqueeze(-1), target, prior), use


def check_choices():
    old, ref = torch.zeros(5, 15), torch.zeros(5, 16)
    old[1:, 1] = 4
    ref[:, 15] = 6
    ref[1, 0] = ref[2, 1] = 7
    index = torch.arange(15, 1, -1)
    target, use = choices(old, ref, index, torch.tensor([2, 2, 2, -100, 2]))
    prior = old.softmax(-1)
    assert use.tolist() == [False]*4+[True]
    torch.testing.assert_close(target[:, 0], prior[:, 0])
    torch.testing.assert_close(target[:4], prior[:4])
    torch.testing.assert_close(target.sum(-1), torch.ones(5))
    assert target[4, 1] > target[4, 2] > target[4, 3]


@torch.no_grad()
def targets(student, teacher, ids, gold):
    from arabic import IDS
    remap = torch.zeros(len(IDS)+1, device=ids.device, dtype=torch.long)
    for letter, idx in IDS.items():
        remap[idx] = teacher.ids[letter]
    index = torch.tensor(teacher.from_gold[1:], device=ids.device)
    if sorted(index.tolist()) != list(range(2, 16)):
        raise ValueError("unexpected label inventory")
    soft = torch.zeros(*ids.shape, 15, device=ids.device)
    counts = torch.zeros(2, device=ids.device, dtype=torch.long)
    err = torch.zeros(2, device=ids.device)
    for parts in grouped_batches(ids):
        for width, idx in parts:
            x = ids[idx, :width]
            old = student(x)
            ref = teacher(remap[x])
            t, use = choices(old, ref, index, gold[idx, :width])
            soft[idx, :width] = t
            counts[0] += use.sum()
            counts[1] += (use & (old.argmax(-1) != t.argmax(-1))).sum()
            err[0] = torch.maximum(err[0], (t.sum(-1)-1).abs().max())
            err[1] = torch.maximum(err[1], (t[..., 0]-old.softmax(-1)[..., 0]).abs().max())
    if not err.max() < 1e-5:
        raise ValueError("invalid probability mass")
    return soft, dict(eligible=int(counts[0]), revised=int(counts[1]),
                      max_sum_error=float(err[0]), max_bare_error=float(err[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "data", "source", "metadata", "library", "target"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--wide", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.runtime/"tools/diacritics/train"))
    check_choices()
    torch.set_num_threads(2)
    torch.manual_seed(301201)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prior = json.loads(args.metadata.read_text())
    verify(args.source, prior["q8_0"]["sha256"])
    target = args.target
    target.mkdir()
    shutil.copyfile(args.data/"dev.txt", target/"dev.txt")
    net = load_model(args.source).requires_grad_(True).to(device)
    dev = Development(list(records(args.data/"dev.txt")), net.base, device)
    stats = dict(source=prior["q8_0"]["sha256"], teacher=DIGESTS["f32"], seed=301201,
                 sources=hashlib.sha256((args.data/"sources.json").read_bytes()).hexdigest(),
                 parameters=sum(p.numel() for p in net.parameters()), history=[dev.score(net)["single"]])
    roles = {"pilot", "related"}
    if args.wide:
        roles.add("hadith")
    ids, gold, last = matched(examples(args.data/"fit.txt", roles), device)
    stats.update(roles=sorted(roles), words=int(((gold >= 0) & last).sum()))
    if stats["words"] != (2266466 if args.wide else 400941):
        raise ValueError("unexpected training coverage")
    print(stats, flush=True)
    teacher = Ichkil(original(Path("."), "f32")).to(device).eval()
    soft, stats["targets"] = targets(net, teacher, ids, gold)
    del teacher
    print(stats["targets"], flush=True)
    torch.manual_seed(301202)
    epochs = 2 if args.wide else 4
    opt = torch.optim.AdamW(net.parameters(), lr=.00006)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00001)
    weights = target/"student.pt"
    for epoch in range(1, epochs+1):
        net.train()
        for parts in grouped_batches(ids):
            opt.zero_grad(set_to_none=True)
            valid = sum((gold[idx, :width] >= 0).sum() for width, idx in parts)
            for width, idx in parts:
                logits = net(ids[idx, :width])
                ce = -(soft[idx, :width]*logits.log_softmax(-1)).sum(-1)
                cost = ce*(gold[idx, :width] >= 0)*(1+.5*last[idx, :width])
                (cost.sum()/valid.clamp_min(1)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        score = dev.score(net)["single"]
        if epoch == 1 or score > max(stats["history"][1:]):
            stats["selected"] = epoch
            torch.save(net.state_dict(), weights)
        stats["history"].append(score)
        print(epoch, score, flush=True)
    net.cpu().eval().load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    for kind in ("f32", "q8_0"):
        path = target/("attention-"+kind+".gguf")
        export(net, path, weights, kind)
        stats[kind] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    stats["precision"] = export_precision(ctypes.CDLL(str(args.library.resolve())), target, net)
    (target/"student.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
