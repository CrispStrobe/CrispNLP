"""Use Ichkil soft targets during training only. Keep the 15-label CrispNLP network."""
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
from train_attention import Development, export, grouped_batches, matched, placement_targets
from train_standalone import examples


@torch.no_grad()
def targets(student, model, ids, gold):
    from arabic import IDS
    remap = torch.zeros(len(IDS)+1, device=ids.device, dtype=torch.long)
    for letter, idx in IDS.items():
        remap[idx] = model.ids[letter]
    index = torch.tensor(model.from_gold, device=ids.device)
    soft = torch.zeros(*ids.shape, 15, device=ids.device)
    labels = gold.clone()
    for parts in grouped_batches(ids):
        for width, idx in parts:
            x = ids[idx, :width]
            raw = model(remap[x])
            probs = (raw/2).softmax(-1)
            mapped = probs.index_select(-1, index)
            mapped[:, :, 0] += probs[:, :, 0]
            soft[idx, :width] = mapped
            labels[idx, :width] = placement_targets(gold[idx, :width], student(x).argmax(-1))
    torch.testing.assert_close(soft[ids != 0].sum(-1), torch.ones_like(ids[ids != 0], dtype=torch.float))
    return labels, soft


def main():
    runtime, data, source, metadata, library, target = map(Path, sys.argv[1:])
    sys.path.insert(0, str(runtime/"tools/diacritics/train"))
    torch.set_num_threads(2)
    torch.manual_seed(291247)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prior = json.loads(metadata.read_text())
    verify(source, prior["q8_0"]["sha256"])
    target.mkdir()
    shutil.copyfile(data/"dev.txt", target/"dev.txt")
    net = load_model(source).requires_grad_(True).to(device)
    dev = Development(list(records(data/"dev.txt")), net.base, device)
    stats = dict(source=prior["q8_0"]["sha256"], teacher=DIGESTS["f32"], seed=291247,
                 sources=hashlib.sha256((data/"sources.json").read_bytes()).hexdigest(),
                 parameters=sum(p.numel() for p in net.parameters()), history=[dev.score(net)["single"]])
    ids, gold, last = matched(examples(data/"fit.txt", {"pilot", "related"}), device)
    stats["words"] = int(((gold >= 0) & last).sum())
    if stats["words"] != 400941:
        raise ValueError("unexpected training coverage")
    print(stats, flush=True)
    teacher = Ichkil(original(Path("."), "f32")).to(device).eval()
    labels, soft = targets(net, teacher, ids, gold)
    del teacher
    print("soft labels verified", flush=True)
    torch.manual_seed(291248)
    opt = torch.optim.AdamW(net.parameters(), lr=.00015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 5, eta_min=.000015)
    weights = target/"student.pt"
    for epoch in range(1, 6):
        net.train()
        for parts in grouped_batches(ids):
            opt.zero_grad(set_to_none=True)
            valid = sum((labels[idx, :width] >= 0).sum() for width, idx in parts)
            for width, idx in parts:
                x = net.encode(ids[idx, :width])
                out = net.classify(F.dropout(x, p=.1))
                y = labels[idx, :width]
                hard = F.cross_entropy(out.transpose(1, 2), y, reduction="none")
                kl = F.kl_div((out/2).log_softmax(-1), soft[idx, :width], reduction="none").sum(-1)
                cost = .35*hard+.65*4*kl*(y >= 0)
                loss = (cost*(1+.5*last[idx, :width])).sum()/valid.clamp_min(1)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        exact = dev.score(net)["single"]
        if epoch == 1 or exact > max(stats["history"][1:]):
            stats["selected"] = epoch
            torch.save(net.state_dict(), weights)
        stats["history"].append(exact)
        print(epoch, exact, flush=True)
    net.cpu().eval().load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    for kind in ("f32", "q8_0"):
        path = target/("attention-"+kind+".gguf")
        export(net, path, weights, kind)
        stats[kind] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    stats["precision"] = export_precision(ctypes.CDLL(str(library.resolve())), target, net)
    (target/"student.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    main()
