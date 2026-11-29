"""
===============================================================================
MODULE: TEMPORAL CONTRASTING DÙNG CONTRASTIVE TRANSFORMER (Zou et al., 2022 - #3)
===============================================================================
Đặt file tại: models/ssl/tstcc/tc_contrastive.py

Giữ NGUYÊN giao diện với tc.py / tc_lstm.py:
    forward(features_aug1, features_aug2, t_samples) -> (nce, proj_context, t_samples)
nên TSTCCModel gọi 2 chiều (w->s, s->w) với cùng t_samples như cũ.

Khác với tc.py (c_t dự đoán tương lai của view KIA bằng các Wk), ở đây theo
Eq. (1)-(3) của bài báo, với view A = features_aug1, view B = features_aug2:

    Z_input     = {c, zA_0 .. zA_t}                    (token c học ngữ cảnh)
    Z_hidden    = TransformerEncoder(Z_input)           (B, t+2, H)
    c_t         = Z_hidden[:, 0]                        -> projection head -> L_C
    Z_output    = {zB_{t+1} .. zB_{t+K}}                (tương lai của view B)
    P^A         = TransformerDecoder(tgt=Z_output, memory=Z_hidden)   (B, K, C)
    L_T^A       = InfoNCE( P^A_{t+k}  vs  zA_{t+k} )    (negative: mẫu khác trong batch)

Gọi 2 chiều (A=weak,B=strong) và (A=strong,B=weak) cho ra L_T^W + L_T^F.

Giả định (bài báo không nói rõ, có thể chỉnh):
    - Negative của L_T: các mẫu khác trong batch ở cùng bước k (như TS-TCC).
    - Positional encoding sinusoid cho cả encoder và decoder (use_pos_enc=True).
    - Decoder không dùng causal mask; số lớp decoder = dec_depth.
===============================================================================
"""

import math

import torch
import torch.nn as nn


class _SinusoidalPE(nn.Module):
    """Positional encoding sinusoid; cắt theo vị trí tuyệt đối bắt đầu từ `start`."""

    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor, start: int = 0) -> torch.Tensor:
        return x + self.pe[start:start + x.size(1)].unsqueeze(0)


class TCContrastiveTransformer(nn.Module):
    def __init__(
            self,
            final_out_channels: int = 128,
            timesteps: int = 3,
            hidden_dim: int = 64,
            depth: int = 4,
            dec_depth: int = 4,
            heads: int = 4,
            mlp_dim: int = 64,
            dropout: float = 0.1,
            use_pos_enc: bool = True,
    ):
        """
        Args:
            final_out_channels: Số kênh đầu ra của backbone (C = 128).
            timesteps         : Số bước tương lai K cần dự đoán.
            hidden_dim        : Chiều ẩn H của Transformer (= chiều c_t).
            depth             : Số lớp Transformer Encoder (bài báo: 4).
            dec_depth         : Số lớp Transformer Decoder.
            heads, mlp_dim    : Số head attention / chiều FFN.
            dropout           : Dropout trong các lớp Transformer.
            use_pos_enc       : Cộng positional encoding sinusoid.
        """
        super().__init__()
        self.num_channels = final_out_channels
        self.timestep = timesteps

        self.embed = nn.Linear(final_out_channels, hidden_dim)
        self.c_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.pos_enc = _SinusoidalPE(hidden_dim) if use_pos_enc else None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)

        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_depth)

        # Đưa đầu ra decoder (H) về không gian z (C) để tính P^T z
        self.out_proj = nn.Linear(hidden_dim, final_out_channels)

        self.lsoftmax = nn.LogSoftmax(dim=-1)

        # Giống tc.py: nén c_t phục vụ Contextual Contrasting (NT-Xent)
        self.projection_head = nn.Sequential(
            nn.Linear(hidden_dim, final_out_channels // 2),
            nn.BatchNorm1d(final_out_channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(final_out_channels // 2, final_out_channels // 4),
        )

    def forward(self,
                features_aug1: torch.Tensor,
                features_aug2: torch.Tensor,
                t_samples=None):
        """
        Args:
            features_aug1: (B, C, T) - view A: cung cấp quá khứ (encoder) và target (z_{t+k}).
            features_aug2: (B, C, T) - view B: cung cấp tương lai cho decoder.
        Returns:
            nce (L_T của view A), proj_context (B, C//4), t_samples
        """
        z_a = features_aug1.transpose(1, 2)  # (B, T, C)
        z_b = features_aug2.transpose(1, 2)

        batch_size, seq_len, _ = z_a.shape
        K = self.timestep

        if t_samples is None:
            t_samples = torch.randint(0, seq_len - K, size=(1,)).item()

        # 1. Encoder trên {c, zA_0..zA_t}
        past = self.embed(z_a[:, :t_samples + 1, :])                       # (B, t+1, H)
        tokens = torch.cat([self.c_token.expand(batch_size, -1, -1), past], dim=1)
        if self.pos_enc is not None:
            tokens = self.pos_enc(tokens, start=0)
        hidden = self.encoder(tokens)                                      # (B, t+2, H)
        c_t = hidden[:, 0, :]                                              # (B, H)

        # 2. Decoder: tgt = tương lai view B, memory = hidden của view A
        tgt = self.embed(z_b[:, t_samples + 1:t_samples + K + 1, :])       # (B, K, H)
        if self.pos_enc is not None:
            tgt = self.pos_enc(tgt, start=t_samples + 2)
        pred = self.out_proj(self.decoder(tgt, hidden))                    # (B, K, C)

        # 3. InfoNCE: P^A_{t+k} so với zA_{t+k}, negative = mẫu khác trong batch
        target = z_a[:, t_samples + 1:t_samples + K + 1, :]                # (B, K, C)
        nce = 0.0
        for k in range(K):
            total = torch.mm(target[:, k, :], pred[:, k, :].t())           # (B, B)
            nce += torch.sum(torch.diag(self.lsoftmax(total)))
        nce /= -1.0 * batch_size * K

        return nce, self.projection_head(c_t), t_samples