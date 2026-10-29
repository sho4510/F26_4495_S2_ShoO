
"""
Transformer encoder for per-scene Blender benchmark regression.

convert all string or value into embedding for this model
don't need complte values
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn


@dataclass
class Config:
    n_numbers: int
    category_sizes: list[int]
    width: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1


class BlenderTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()

        if cfg.width % cfg.heads:
            raise ValueError("width must be divisible by heads")

        self.cfg = cfg

        # A learned vector for every numerical column.
        self.num_scale = nn.Parameter(
            torch.randn(cfg.n_numbers, cfg.width) / math.sqrt(cfg.width)
        )

        self.num_bias = nn.Parameter(
            torch.zeros(cfg.n_numbers, cfg.width)
        )

        # Categorical features describe execution conditions.
        self.category_embeddings = nn.ModuleList([
            nn.Embedding(size + 1, cfg.width, padding_idx=0)
            for size in cfg.category_sizes
        ])

        # Token used to collect the output.
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, cfg.width)
        )

        layer = nn.TransformerEncoderLayer(
            d_model=cfg.width,
            nhead=cfg.heads,
            dim_feedforward=cfg.width * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=cfg.layers,
            enable_nested_tensor=False,
        )

        self.regressor = nn.Linear(cfg.width, 1)

    def forward(
        self,
        numerical: torch.Tensor,
        categories: torch.Tensor,
    ):
        # [batch, number_fields]
        # ->
        # [batch, number_fields, width]
        number_tokens = (
            numerical.unsqueeze(-1)
            * self.num_scale.unsqueeze(0)
            + self.num_bias.unsqueeze(0)
        )

        category_tokens = torch.stack([
            emb(categories[:, idx])
            for idx, emb in enumerate(self.category_embeddings)
        ], dim=1)

        cls = self.cls_token.expand(
            numerical.size(0), -1, -1
        )

        sequence = torch.cat(
            [cls, number_tokens, category_tokens],
            dim=1,
        )

        encoded = self.encoder(sequence)

        return self.regressor(
            encoded[:, 0]
        ).squeeze(-1)