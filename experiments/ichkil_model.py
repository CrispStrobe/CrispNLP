"""Reconstruct the native Ichkil 0.3.0 graph for supervised domain adaptation."""
import hashlib

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paired_arabic import fetch

REVISION = "e34a516ccb4105939ac611bb1b665117f8563358"
ROOT = f"https://huggingface.co/cstr/ichkil-GGUF/resolve/{REVISION}/"
DIGESTS = {"f32": "c19e049de757595c867d9ea84f18218c0c20f07452b6fd62f0ca0b93e1c5ec86",
           "q8_0": "58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd"}


def original(folder, kind):
    path = folder/f"ichkil-{kind}.gguf"
    if not path.exists():
        path.write_bytes(fetch(ROOT+path.name, DIGESTS[kind]))
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[kind]:
        raise ValueError("unexpected upstream weights")
    return path


def segments(ids, width, space):
    # On normalized reports only spaces can provide an early boundary.
    start = 0
    while start < len(ids):
        end = min(start+width, len(ids))
        if end < len(ids):
            end = next((p+1 for p in range(end-1, start-1, -1) if ids[p] == space), end)
        yield start, end
        start = end


def metadata(reader, name):
    return reader.fields["diacritizer."+name].contents()


class Ichkil(nn.Module):
    """Match the pinned converter's concatenated GRU outputs and folded expert layer."""

    def __init__(self, path):
        super().__init__()
        from train_attention import Block
        from arabic import LABELS
        reader = gguf.GGUFReader(str(path))
        self.config = {k: metadata(reader, k) for k in (
            "rnn.kind", "rnn.layers", "rnn.merge", "residual", "window", "overlap",
            "unknown_id", "attention_layers", "attention_heads")}
        self.ids = {chr(c): i for c, i in zip(metadata(reader, "char.codepoints"),
                                               metadata(reader, "char.ids"), strict=True)}
        self.skip = set(metadata(reader, "char.skip"))
        self.spaces = set(metadata(reader, "char.spaces"))
        self.letters = "".join(map(chr, metadata(reader, "head.marks.letters")))
        self.labels = metadata(reader, "head.marks.labels")
        self.to_gold = [LABELS.index(x) for x in self.labels]
        self.from_gold = [1]+[self.labels.index(x) for x in LABELS[1:]]
        self.embed = nn.Embedding(175, 320)
        self.rnn = nn.GRU(320, 160, 3, bidirectional=True, batch_first=True)
        self.norm = nn.LayerNorm(320)
        self.attn = nn.ModuleList(Block(320, 8) for _ in range(2))
        self.ff = nn.ModuleDict(dict(up=nn.Linear(320, 5120), down=nn.Linear(5120, 160)))
        self.head_norm = nn.LayerNorm(160)
        self.head = nn.ModuleDict(dict(marks=nn.Linear(160, 16)))
        state = {}
        for tensor in reader.tensors:
            if tensor.tensor_type != gguf.GGMLQuantizationType.F32:
                raise ValueError("use the pinned upstream F32 source")
            name, transpose = self.parameter_key(tensor.name)
            value = torch.from_numpy(np.array(tensor.data, copy=True))
            state[name] = value.T.contiguous() if transpose else value
        self.names = [t.name for t in reader.tensors]
        self.load_state_dict(state, strict=True)

    @staticmethod
    def parameter_key(name):
        if not name.startswith("rnn."):
            return name, False
        _, layer, direction, key = name.split(".")
        param = dict(wx="weight_ih", wh="weight_hh", bx="bias_ih", bh="bias_hh")[key]
        suffix = "_reverse" if direction == "bwd" else ""
        return f"rnn.{param}_l{layer}{suffix}", key == "wh"

    def features(self, ids, lengths=None):
        x = self.embed(ids)
        if lengths is None:
            y = self.rnn(x)[0]
            mask = None
        else:
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            y = nn.utils.rnn.pad_packed_sequence(self.rnn(packed)[0], batch_first=True, total_length=x.size(1))[0]
            mask = (torch.arange(x.size(1), device=ids.device)[None, :] < lengths.to(ids.device)[:, None])[:, None, None, :]
        h = self.norm(x+y)
        for block in self.attn:
            h = block(h, mask)
        return self.head_norm(self.ff.down(F.gelu(self.ff.up(h))))

    def forward(self, ids, lengths=None):
        return self.head.marks(self.features(ids, lengths))

    def export(self, path, weights, dtype):
        from arabic import convert
        writer = convert.Writer(str(path), dtype)
        writer.header(name="CrispNLP Arabic domain adaptation of Ichkil 0.3.0",
                      author="Maaouia BenHamed and CrispStrobe", licence="MIT AND CC-BY-4.0",
                      url="https://github.com/CrispStrobe/CrispNLP", language="ar", source=weights, **self.config)
        writer.characters(self.ids, self.skip, self.spaces)
        writer.heads([("marks", self.labels, self.letters)])
        state = self.state_dict()
        for key in self.names:
            name, transpose = self.parameter_key(key)
            value = state[name].detach().cpu().numpy()
            small = key.endswith(".wx") or (key.startswith(("attn.", "ff.")) and value.ndim == 2)
            writer.tensor(key, value.T if transpose else value, matrix=small)
        writer.close()
