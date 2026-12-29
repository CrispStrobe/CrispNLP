"""Offline recurrent encoder. All padding is on the right, with a fixed inference width."""
import torch
from torch import nn


class Context(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, width * 3)
        self.mix = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, mask):
        batch, size, width = x.shape
        q, k, v = (z.view(batch, size, 4, width // 4).transpose(1, 2)
                   for z in self.qkv(x).chunk(3, -1))
        z = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        return self.norm(x + self.mix(z.transpose(1, 2).reshape(x.shape)))


class Sentence(nn.Module):
    def __init__(self, vocab, width, layers=3, attention=2, experts=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, width, padding_idx=0)
        self.gru = nn.GRU(width, width, layers, batch_first=True, dropout=.16 if layers > 1 else 0., bidirectional=True)
        self.context = nn.ModuleList(Context(width) for _ in range(attention))
        self.gate = nn.Linear(width, experts)
        self.experts = nn.Linear(width, width * experts)
        self.dropout = nn.Dropout(.16)

    def forward(self, ids):
        x = self.embed(ids)
        variable = ids.ndim == 3
        if variable:
            x = x.sum(2)
            ids = ids[:, :, 0]
        x = self.dropout(x)
        if variable:
            lengths = (ids != 0).sum(1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            hidden, _ = nn.utils.rnn.pad_packed_sequence(self.gru(packed)[0], batch_first=True)
        else:
            hidden = self.gru(x)[0]
        left, right = hidden.chunk(2, -1)
        x = left + right
        for layer in self.context:
            x = layer(x, ids != 0)
        scores = self.gate(x).softmax(-1)
        alternatives = self.experts(x).view(*scores.shape, x.shape[-1]).tanh()
        return self.dropout(x + (scores.unsqueeze(-1) * alternatives).sum(-2))
