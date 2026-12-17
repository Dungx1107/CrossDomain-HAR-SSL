"""
===============================================================================
MODULE: TS-TCC SIAMESE MODEL WRAPPER
===============================================================================
Mục đích:
    Đóng gói Encoder + Temporal Contrasting (TC) + Contextual Contrasting (NT-Xent)
    vào cùng một class để trainer chỉ cần gọi một lần.

Tham chiếu logic:
    Cách gọi trong `trainer.py` của repo gốc emadeldeen24/TS-TCC:
        z_weak   = model(x_weak)
        z_strong = model(x_strong)
        loss_tc, context = temporal_contr_model(z_weak, z_strong)
        loss_cc = NTXentLoss(context_weak, context_strong)
        loss_total = loss_tc + 0.7 * loss_cc

Cấu trúc luồng:
    x_weak, x_strong  (B, 6, 128)
        -> Encoder (TSTCCEncoder)
        -> z_weak, z_strong  (B, 128, 18)
        -> TC 2 chiều: TS-TCC lấy t độc lập, TCCT dùng t chung
        -> loss_tc = loss_tc_w2s + loss_tc_s2w
        -> context_w, context_s  (B, 32)
        -> NT-Xent  ->  loss_cc
        -> loss_total = 1.0 * loss_tc + 0.7 * loss_cc
===============================================================================
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from models.ssl.tstcc.settings import resolve_tc_timesteps

from models.encoders.tstcc_encoder import TSTCCEncoder
from models.ssl.tstcc.tc import TC
from models.ssl.tstcc.tc_lstm import TCLSTM
from models.ssl.tstcc.tc_contrastive import TCContrastiveTransformer
from losses.nt_xent import NTXentLoss


class TSTCCModel(nn.Module):
    """
    Wrapper gộp Encoder + Temporal Contrasting + Contextual Contrasting.

    Không có gì mới về mặt kiến trúc — chỉ gom logic mà repo gốc viết rải rác
    trong trainer.py vào một chỗ cho gọn.
    """

    def __init__(
        self,
        encoder: nn.Module = None,
        in_channels: int = 6,
        feature_dim: int = 128,
        timesteps: Optional[int] = None,
        tc_hidden_dim: int = 64,
        tc_depth: int = 4,
        tc_heads: int = 4,
        tc_mlp_dim: int = 64,
        lambda1: float = 1.0,
        lambda2: float = 0.7,
        temperature: float = 0.2,
        tc_type: str = "transformer",
        tc_lstm_layers: int = 1,
        tc_dec_depth: int = 4,
        tc_dropout: float = 0.1,
        tc_pos_enc: bool = True,
    ):
        """
        Args:
            encoder       : Backbone (mặc định TSTCCEncoder 3-block).
            in_channels   : Số kênh cảm biến (6).
            feature_dim   : Số kênh đặc trưng encoder (128).
            timesteps     : K bước tương lai; None tự suy ra từ backbone (standard=3, tstcc=6).
            tc_hidden_dim : Chiều ẩn Transformer trong TC (64).
            tc_depth      : Số layer Transformer trong TC (4).
            tc_heads      : Số head attention (4).
            tc_mlp_dim    : Chiều FFN trong TC (64).
            lambda1       : Trọng số L_TC (1.0 theo bài báo).
            lambda2       : Trọng số L_CC (0.7 theo bài báo).
            temperature   : Nhiệt độ NT-Xent (0.2 theo bài báo).
            tc_type       : 'transformer' (gốc) | 'lstm' (thay Seq_Transformer bằng LSTM)
                            | 'contrastive_transformer' (Encoder-Decoder xuyên 2 view, Zou et al. 2022).
            tc_lstm_layers: Số lớp LSTM khi tc_type='lstm' (tc_depth/heads/mlp_dim bị bỏ qua).
            tc_dec_depth  : Số lớp Decoder khi tc_type='contrastive_transformer'.
            tc_dropout    : Dropout Transformer khi tc_type='contrastive_transformer'.
            tc_pos_enc    : Positional encoding khi tc_type='contrastive_transformer'.
        """
        super().__init__()

        self.lambda1 = lambda1
        self.lambda2 = lambda2

        # 1. Encoder
        self.encoder = encoder if encoder is not None else TSTCCEncoder(
            in_channels=in_channels,
            feature_dim=feature_dim,
            kernel_size=8,
            dropout=0.35,
        )

        # 2. Temporal Contrasting
        timesteps = resolve_tc_timesteps(self.encoder, timesteps, in_channels)
        self.timesteps = timesteps

        self.tc_type = tc_type
        if tc_type == "transformer":
            self.tc = TC(
                final_out_channels=feature_dim,
                timesteps=timesteps,
                hidden_dim=tc_hidden_dim,
                depth=tc_depth,
                heads=tc_heads,
                mlp_dim=tc_mlp_dim,
            )
        elif tc_type == "lstm":
            self.tc = TCLSTM(
                final_out_channels=feature_dim,
                timesteps=timesteps,
                hidden_dim=tc_hidden_dim,
                num_layers=tc_lstm_layers,
            )
        elif tc_type == "contrastive_transformer":
            self.tc = TCContrastiveTransformer(
                final_out_channels=feature_dim,
                timesteps=timesteps,
                hidden_dim=tc_hidden_dim,
                depth=tc_depth,
                dec_depth=tc_dec_depth,
                heads=tc_heads,
                mlp_dim=tc_mlp_dim,
                dropout=tc_dropout,
                use_pos_enc=tc_pos_enc,
            )
        else:
            raise ValueError(
                f"tc_type không hợp lệ: '{tc_type}' (chọn 'transformer' | 'lstm' | 'contrastive_transformer')"
            )

        # 3. Contextual Contrasting
        self.nt_xent = NTXentLoss(temperature=temperature)

    def forward(self, x_weak: torch.Tensor, x_strong: torch.Tensor):
        """
        Args:
            x_weak   : (B, in_channels, seq_len)
            x_strong : (B, in_channels, seq_len)
        Returns:
            loss_total : scalar
            loss_tc    : scalar (chỉ để log)
            loss_cc    : scalar (chỉ để log)
        """

        # ---------------------------------------------------------------
        # 1. Encoder: (B, C, T_in) -> (B, feature_dim, T_out)
        # ---------------------------------------------------------------
        z_weak = self.encoder(x_weak)
        z_strong = self.encoder(x_strong)

        if self.tc_type == "contrastive_transformer":
            # Zou et al., Algorithm 1: split both views at the same cutoff.
            # Eq. (3) uses dot products of the encoder latents.
            t = torch.randint(0, z_weak.size(-1) - self.timesteps, (1,)).item()
            loss_tc1, context_w, _ = self.tc(z_weak, z_strong, t_samples=t)
            loss_tc2, context_s, _ = self.tc(z_strong, z_weak, t_samples=t)
        else:
            # Original TS-TCC: normalize channels and let each direction draw t.
            z_weak = F.normalize(z_weak, dim=1)
            z_strong = F.normalize(z_strong, dim=1)
            loss_tc1, context_w, _ = self.tc(z_weak, z_strong)
            loss_tc2, context_s, _ = self.tc(z_strong, z_weak)
        loss_tc = loss_tc1 + loss_tc2

        # ---------------------------------------------------------------
        # 4. Contextual Contrasting (NT-Xent)
        # ---------------------------------------------------------------
        loss_cc = self.nt_xent(context_w, context_s)

        # ---------------------------------------------------------------
        # 5. Tổng loss
        # ---------------------------------------------------------------
        loss_total = self.lambda1 * loss_tc + self.lambda2 * loss_cc

        return loss_total, loss_tc, loss_cc