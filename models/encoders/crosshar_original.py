"""CrossHAR's base_v1 pretraining encoder, adapted to (B, C, T) tensors.

Architecture reference: https://github.com/kingdomrush2/CrossHAR/blob/main/models.py
"""

import torch
from torch import nn
from torch.nn import functional as F


class _SensorEmbedding(nn.Module):
    def __init__(self, in_channels: int, hidden: int, max_seq_len: int):
        super().__init__()
        self.sensor_projection = nn.Linear(in_channels, hidden)
        self.position = nn.Embedding(max_seq_len, hidden)
        self.norm = nn.LayerNorm(hidden, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.shape[1], device=x.device)
        # The reference applies the same LayerNorm before and after adding positions.
        return self.norm(self.norm(self.sensor_projection(x)) + self.position(positions))


class _SelfAttentionBlock(nn.Module):
    def __init__(self, hidden: int, heads: int, hidden_ff: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(hidden, 3 * hidden)
        self.attention_projection = nn.Linear(hidden, hidden)
        self.attention_norm = nn.LayerNorm(hidden, eps=1e-12)
        self.feed_forward = nn.Sequential(nn.Linear(hidden, hidden_ff), nn.GELU(), nn.Linear(hidden_ff, hidden))
        self.output_norm = nn.LayerNorm(hidden, eps=1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query, key, value = self.qkv(x).chunk(3, dim=-1)
        query, key, value = (
            tensor.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            for tensor in (query, key, value)
        )
        attended = F.scaled_dot_product_attention(query, key, value)
        attended = attended.transpose(1, 2).flatten(2)
        # Unlike a stock TransformerEncoderLayer, the first skip uses the
        # attention output, not the input to attention (as in CrossHAR).
        x = self.attention_norm(attended + self.attention_projection(attended))
        return self.output_norm(x + self.feed_forward(x))


class CrossHAROriginalEncoder(nn.Module):
    """One Transformer block with no pooling or patching; output is (B, 72, T)."""

    feature_dim = 72

    def __init__(self, in_channels: int = 6, max_seq_len: int = 128):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.embedding = _SensorEmbedding(in_channels, self.feature_dim, max_seq_len)
        self.block = _SelfAttentionBlock(self.feature_dim, heads=4, hidden_ff=144)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] > self.max_seq_len:
            raise ValueError(f"CrossHAR input length {x.shape[-1]} exceeds {self.max_seq_len}")
        return self.block(self.embedding(x.transpose(1, 2))).transpose(1, 2).contiguous()
