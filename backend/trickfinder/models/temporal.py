"""Multi-head temporal transformer over pose features.

One shared encoder, one classification head per trick component
(see taxonomy.HEADS). Small on purpose: trains on a laptop CPU in minutes on
synthetic data and in seconds per epoch on a Colab GPU.
"""

from __future__ import annotations

import torch
from torch import nn

from ..features.kinematics import FEATURE_DIM
from ..taxonomy import HEADS
from .window import SEQ_LEN

# Taxonomy heads, plus `is_jump`: was this window a real jump at all? Kept out
# of taxonomy.HEADS so trick names never depend on it.
EXTRA_HEADS = {"is_jump": 2}
HEAD_NAMES = list(HEADS) + list(EXTRA_HEADS)


class TrickTransformer(nn.Module):
    def __init__(self, in_dim: int = FEATURE_DIM, d: int = 128, layers: int = 4,
                 n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_in = nn.LayerNorm(in_dim)
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.randn(1, SEQ_LEN, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool = nn.Linear(d, 1)
        self.out_norm = nn.LayerNorm(d)
        sizes = {**{h: len(v) for h, v in HEADS.items()}, **EXTRA_HEADS}
        self.heads = nn.ModuleDict({h: nn.Linear(d, n) for h, n in sizes.items()})

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.inp(self.norm_in(x)) + self.pos
        h = self.encoder(h)
        w = torch.softmax(self.pool(h), dim=1)          # attention pooling over time
        z = self.out_norm((w * h).sum(1))
        return tuple(self.heads[name](z) for name in HEAD_NAMES)
