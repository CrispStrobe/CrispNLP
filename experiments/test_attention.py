"""Check the attention export, then compare the old and new Arabic Q8 decoders."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from adapt_recurrent import initialize
from evaluate_recurrent import paired, PANELS
from probe_recurrent import compare, native
from standalone import inputs, records
from train_attention import (Attention, Development, conditional_loss, export, grouped_batches, internal_targets,
                             joint_loss, placement_targets, windows)
from train_standalone import examples


def check_joint():
    gold = torch.tensor([-100, -100, 0, 0, 5, 6])
    pilot = torch.tensor([0, 2, 0, 2, 0, 4])
    torch.testing.assert_close(placement_targets(gold, pilot), torch.tensor([-100, -100, 0, 2, 0, 6]))
    final = torch.tensor([False, True, True, False, True, True])
    labels = internal_targets(gold, placement_targets(gold, pilot), final)
    torch.testing.assert_close(labels, torch.tensor([-100, -100, 0, 2, 5, 6]))
    scores = torch.randn(len(gold), 7, requires_grad=True)
    mixed = joint_loss(scores, labels, gold, .25)
    expected = -scores.log_softmax(1)
    torch.testing.assert_close(mixed[3], .75*expected[3, 2]+.25*expected[3, 0])
    torch.testing.assert_close(mixed[final], joint_loss(scores, gold, gold, 0)[final])
    guided = placement_targets(gold, pilot)
    reference = torch.where(final, guided, gold)
    keep = joint_loss(scores, guided, reference, .25)
    torch.testing.assert_close(keep[final], joint_loss(scores, guided, gold, 0)[final])
    torch.testing.assert_close(keep[~final], mixed[~final])
    mixed.sum().backward()
    if scores.grad[:2].count_nonzero():
        raise ValueError("ignored letters entered mixed supervision")
    logits = scores.detach().T.unsqueeze(0).requires_grad_()
    extra = conditional_loss(logits, gold[None])
    shifted = logits.detach().clone()
    shifted[:, 0] += 100
    torch.testing.assert_close(extra, conditional_loss(shifted, gold[None]))
    torch.testing.assert_close(extra[0, 4:], -scores[4:, 1:].log_softmax(1)[[0, 1], [4, 5]])
    extra.sum().backward()
    if (extra[0, :4].count_nonzero() or logits.grad[:, 0].count_nonzero()
            or logits.grad[:, :, :4].count_nonzero() or not (logits.grad[0, 1:, 4:].abs().sum(0) > 0).all()):
        raise ValueError("incorrect conditional supervision")
    ids = torch.tensor([[2, 1, 2], [2, 3, 0], [1, 0, 0], [3, 0, 0], [4, 5, 0]])
    covered = []
    for parts in grouped_batches(ids, size=3):
        for width, idx in parts:
            if not torch.all(ids[idx, :width] != 0) or torch.any(ids[idx, width:]):
                raise ValueError("invalid recurrent context")
            covered.extend(idx.tolist())
    if sorted(covered) != list(range(len(ids))):
        raise ValueError("training windows omitted or duplicated")
    from arabic import IDS, LABELS, Tagger
    net = Attention(Tagger(len(IDS)+1, 32, [len(LABELS)], 0.), joint=True)
    net(ids).square().mean().backward()
    for param in (net.base.rnn[0].weight_ih_l0, net.blocks[0].scale1, net.base.heads[0].weight):
        if param.grad is None or not param.grad.abs().sum() > 0:
            raise ValueError("missing joint training gradient")


def check_windows():
    for length in (0, 1, 24, 127, 128, 129, 178, 191, 192, 193, 320, 657):
        ids = [1 if i % 5 == 4 else i+2 for i in range(length)]
        covered = []
        for piece, keep in windows(ids):
            if len(piece) != min(128, length):
                raise ValueError("invalid inference width")
            covered.extend(piece[i] for i in keep)
        if covered != [x for x in ids if x != 1]:
            raise ValueError("overlapping or missing ownership")


@torch.no_grad()
def check_block(library):
    from arabic import IDS, LABELS, Tagger
    torch.manual_seed(2901)
    net = Attention(Tagger(len(IDS)+1, 32, [len(LABELS)], 0.)).eval()
    ids = torch.randint(1, len(IDS)+1, (4, 97))
    torch.testing.assert_close(net(ids), net.base(ids)[0], rtol=0, atol=0)
    # Exercise mixing even if the development gate selects the initial checkpoint.
    for block in net.blocks:
        block.scale1.fill_(.25)
        block.scale2.fill_(.25)
    with tempfile.TemporaryDirectory() as work:
        weight = Path(work)/"probe.pt"
        torch.save(net.blocks.state_dict(), weight)
        path = Path(work)/"probe.gguf"
        export(net, path, weight, "f32")
        actual = native(library, path, ids.numpy(), len(LABELS))
        diff = float(abs(net(ids).numpy()-actual).max())
        if not diff < 1e-4:
            raise ValueError(f"attention export difference {diff}")
        return diff


@torch.no_grad()
def accuracy(library, data, source, metadata):
    from arabic import IDS, LABELS, Tagger
    model = Attention(initialize(source, Tagger, IDS, LABELS)).eval()
    checkpoint = model if "joint" in metadata else model.blocks
    checkpoint.load_state_dict(torch.load(data/"attention.pt", weights_only=True, map_location="cpu"))
    first = initialize(data/"pilot.gguf", Tagger, IDS, LABELS).eval()
    unpadded = Development(list(records(data/"dev.txt")), first, "cpu").score(model)
    best = metadata["history"][metadata["selected"]]
    objective = metadata.get("objective", "spelling")
    if unpadded["words"] != best["words"] or abs(unpadded[objective]-best[objective]) > 2:
        raise ValueError("unexpected checkpoint")
    return dict(unpadded=unpadded, **export_precision(library, data, model))


@torch.no_grad()
def export_precision(library, data, model):
    from arabic import LABELS, tensors
    x, ref, final = tensors(examples(data/"dev.txt", None), "cpu")
    scores = torch.cat([model(piece) for piece in x.split(64)]).numpy()
    fp, q8 = [native(library, data/("attention-"+kind+".gguf"), x.numpy(), len(LABELS))
              for kind in ("f32", "q8_0")]
    exact = compare(scores, fp, ref.numpy(), final.numpy())
    if exact["max_abs"] >= .005:
        raise ValueError(f"float export mismatch {exact}")
    return dict(windows=len(x), export=exact,
                quantization=compare(fp, q8, ref.numpy(), final.numpy()))


def main():
    runtime, directory, source, library, binary = sys.argv[1:]
    sys.path.insert(0, str(Path(runtime)/"tools/diacritics/train"))
    torch.set_num_threads(2)
    lib = ctypes.CDLL(str(Path(library).resolve()))
    check_windows()
    check_joint()
    probe = check_block(lib)
    print("synthetic attention", probe, flush=True)
    data, original = Path(directory), Path(source)
    metadata = json.loads((data/"attention.json").read_text())
    pilot, candidate = data/"pilot.gguf", data/"attention-q8_0.gguf"
    for path, digest in ((original, metadata["source"]), (pilot, metadata["pilot"]),
                         (candidate, metadata["q8_0"]["sha256"]),
                         (data/"attention-f32.gguf", metadata["f32"]["sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("network mismatch")
    precision = accuracy(lib, data, original, metadata)
    print("precision", precision, flush=True)
    checks = dict(probe=probe, precision=precision, panels={})
    for panel in ("dev", *PANELS):
        rows = list(records(data/(panel+".txt")))
        bare = inputs(rows)
        single = metadata.get("objective") == "single"
        first = None if single else subprocess.check_output([binary, "--base", pilot], input=bare, text=True)

        def revise(path):
            if single:
                return subprocess.check_output([binary, "--base", path], input=bare, text=True)
            args = [binary, "--vowel-spelling", "--revise", path]
            return subprocess.check_output(args, input=first, text=True)

        old, new = revise(original), revise(candidate)
        if panel == "fresh" and not single:
            full = [binary, "--vowel-spelling", "--compact", pilot, candidate]
            if new != subprocess.check_output(full, input=bare, text=True):
                raise ValueError("compact and sequential output differ")
        checks["panels"][panel] = paired(rows, old.splitlines(), new.splitlines())
        print(panel, checks["panels"][panel]["total"], flush=True)
    (data/"attention-native.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    main()
