"""Ordinary Transformer encoder, with numeric and software-context tokens.
No device names, product IDs, or prices are input features.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    numeric_width: int
    category_sizes: list[int]
    d_model: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1


class PerformanceModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.d_model % config.heads:
            raise ValueError("d_model must divide by heads")
        if config.numeric_width < 1 or config.layers < 1:
            raise ValueError("Invalid dimensions")
        self.scale = nn.Parameter(torch.empty(config.numeric_width, config.d_model))
        self.bias = nn.Parameter(torch.empty(config.numeric_width, config.d_model))
        # Categories are backend, OS, workload, version and CPU/GPU role;
        # NOT model names. Each is a separate typed feature token.
        self.context = nn.ModuleList(
            [
                nn.Embedding(n + 1, config.d_model, padding_idx=0)
                for n in config.category_sizes
            ]
        )
        self.cls = nn.Parameter(torch.empty(1, 1, config.d_model))
        layer = nn.TransformerEncoderLayer(
            config.d_model,
            config.heads,
            config.d_model * 4,
            config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            config.layers,
            norm=nn.LayerNorm(config.d_model),
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(config.d_model, 1)
        nn.init.normal_(self.scale, std=1 / math.sqrt(config.d_model))
        nn.init.normal_(self.bias, std=0.02)
        nn.init.normal_(self.cls, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.zeros_(m.in_proj_bias)

    def forward(self, numeric, categories):
        tokens = numeric.unsqueeze(-1) * self.scale.unsqueeze(0) + self.bias.unsqueeze(
            0
        )
        context = torch.stack(
            [emb(categories[:, i]) for i, emb in enumerate(self.context)], dim=1
        )
        tokens = torch.cat(
            [self.cls.expand(len(numeric), -1, -1), tokens, context], dim=1
        )
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)

    def configuration(self):
        return asdict(self.config)
