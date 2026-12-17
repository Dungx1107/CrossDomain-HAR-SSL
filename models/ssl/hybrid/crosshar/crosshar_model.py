"""
===============================================================================
MODULE: CROSSHAR ARCHITECTURE (PRETRAIN HIERARCHICAL MODEL & CLASSIFIER - 5 LỚP)
===============================================================================
"""

import sys
import math
from pathlib import Path
from typing import Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from losses.nt_xent import NTXentLoss
from config.methods.crosshar_config import CrossHARConfig
from models.ssl.tstcc.attention import Seq_Transformer
from models.ssl.hybrid.crosshar.mask_generator import SegmentMaskGenerator
from models.encoders.builder import build_encoder


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 128, max_len: int = 32):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.pe.size(1):
            raise ValueError(f"seq_len={seq_len} vượt quá max_len={self.pe.size(1)}")
        return x + self.pe[:, :seq_len, :]


class TransformerContextModule(nn.Module):
    def __init__(
            self,
            d_model: int = 128,
            nhead: int = 4,
            dim_feedforward: int = 256,
            dropout: float = 0.1,
            max_len: int = 32
    ):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_t = z.permute(0, 2, 1)
        z_t = self.pos_encoder(z_t)
        out = self.transformer(z_t)
        return out.permute(0, 2, 1)


class SensorReconstructionHead(nn.Module):
    """CrossHAR-style Linear -> GELU -> LayerNorm -> Linear masked prediction.

    Original CrossHAR preserves the temporal grid. For a pooled comparison
    backbone, align latent features to the input grid BEFORE the nonlinear head;
    do not interpolate already reconstructed sensor values. This adapter does
    not recover temporal information discarded by the selected backbone.
    """
    def __init__(self, feature_dim: int = 128, out_channels: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.LayerNorm(feature_dim, eps=1e-12),
            nn.Linear(feature_dim, out_channels),
        )

    def forward(self, z: torch.Tensor, output_length: int) -> torch.Tensor:
        if z.shape[-1] != output_length:
            z = F.interpolate(z, size=output_length, mode="linear", align_corners=False)
        return self.net(z.transpose(1, 2)).transpose(1, 2)


class ContrastiveProjectionHead(nn.Module):
    """Context-token Transformer and MLP from the official CrossHAR head.

    Sizes of the projection adapt to the shared encoder's feature dimension.
    Reference: kingdomrush2/CrossHAR, Contrastive.py (hidden=100, depth=1).
    """
    def __init__(self, in_dim: int = 128):
        super().__init__()
        self.seq_transformer = Seq_Transformer(
            patch_size=in_dim, dim=100, depth=1, heads=4, mlp_dim=64,
        )
        self.projection_head = nn.Sequential(
            nn.Linear(100, in_dim // 2),
            nn.BatchNorm1d(in_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim // 2, in_dim // 4),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        context = self.seq_transformer(z.transpose(1, 2))
        return self.projection_head(context)


class FeatureMixerClassificationHead(nn.Module):
    def __init__(self, in_features: int = 128, num_classes: int = 5, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features, in_features)
        self.bn = nn.BatchNorm1d(in_features)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.flatten(self.pool(x))
        h = self.drop(self.relu(self.bn(self.fc1(h))))
        return self.classifier(h)


class CrossHARPretrainModel(nn.Module):
    def __init__(
            self,
            backbone_type: str = "cnn_transformer",
            in_channels: int = 6,
            feature_dim: int | None = None,
            feature_length: int = 128,
            mask_ratio: float = 0.15,
            temperature: float = 0.2,
            mask_prob: float = CrossHARConfig.MASK_PROB,
    ):
        super().__init__()
        self.feature_length = feature_length
        if not 0 <= mask_prob <= 1:
            raise ValueError("mask_prob must be in [0, 1]")
        self.mask_prob = mask_prob
        self.nt_xent = NTXentLoss(temperature=temperature)

        self.encoder = build_encoder(backbone_type=backbone_type, in_channels=in_channels)
        self.feature_dim = feature_dim if feature_dim is not None else getattr(self.encoder, "feature_dim", 128)
        self.mask_generator = SegmentMaskGenerator(mask_ratio=mask_ratio)
        self.decoder = SensorReconstructionHead(self.feature_dim, in_channels)
        self.proj_head = ContrastiveProjectionHead(in_dim=self.feature_dim)

    def _masked_encode(self, x: torch.Tensor):
        mask = self.mask_generator(x)
        # Official Preprocess4Mask draws ONE Bernoulli decision per view/sample.
        # With p=0.8 zero ALL selected positions; otherwise leave them visible.
        # Prediction targets remain the full selected ~15% in BOTH cases.
        zero_selected = torch.rand(x.shape[0], 1, 1, device=x.device) < self.mask_prob
        z = self.encoder(x.masked_fill(mask & zero_selected, 0.0))
        return z, mask

    def _reconstruction(self, z: torch.Tensor, x: torch.Tensor, mask: torch.Tensor):
        reconstructed = self.decoder(z, output_length=x.shape[-1])
        # Only selected positions are prediction targets; no visible-value loss.
        loss = (reconstructed - x).square().masked_select(mask).mean()
        return loss, reconstructed

    def forward_msm(self, x_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-view utility; joint training below reconstructs BOTH views."""
        z, mask = self._masked_encode(x_raw)
        return self._reconstruction(z, x_raw, mask)

    def forward_contrastive(self, x_neg: torch.Tensor, x_pos: torch.Tensor) -> torch.Tensor:
        """Both arguments are positive-pair views, despite the legacy names."""
        z_weak, _ = self._masked_encode(x_neg)
        z_strong, _ = self._masked_encode(x_pos)
        return self.nt_xent(self.proj_head(z_weak), self.proj_head(z_strong))

    def forward(
            self,
            x_raw: torch.Tensor,
            x_neg: torch.Tensor,
            x_pos: torch.Tensor,
            alpha: float = 6.0,
            beta: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """Shared masked representations for MSM and contrastive regularization.

        x_raw is retained for dataset/API compatibility; reconstruction targets
        are the two augmented, normalized views, as in the official trainer.
        """
        z_weak, mask_weak = self._masked_encode(x_neg)
        z_strong, mask_strong = self._masked_encode(x_pos)
        loss_weak, reconstruction = self._reconstruction(z_weak, x_neg, mask_weak)
        loss_strong, _ = self._reconstruction(z_strong, x_pos, mask_strong)
        loss_m = 0.5 * (loss_weak + loss_strong)
        loss_r = (
            self.nt_xent(self.proj_head(z_weak), self.proj_head(z_strong))
            if beta > 0.0 else loss_m.new_zeros(())
        )
        return {
            "loss_total": alpha * loss_m + beta * loss_r,
            "loss_m": loss_m,
            "loss_r": loss_r,
            "x_recon": reconstruction,
        }


class CrossHARClassifier(nn.Module):
    def __init__(
            self,
            encoder: nn.Module,
            feature_dim: int = 128,
            feature_length: int = 128,
            num_classes: int = 5,
            dropout: float = 0.3
    ):
        super().__init__()
        self.encoder = encoder
        self.context_module = TransformerContextModule(
            d_model=feature_dim, nhead=4, dropout=dropout, max_len=feature_length
        )
        self.classifier = FeatureMixerClassificationHead(
            in_features=feature_dim, num_classes=num_classes, dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        c = self.context_module(z)
        return self.classifier(c)
