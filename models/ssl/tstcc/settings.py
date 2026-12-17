"""Resolve prediction horizon from the actual encoder output, not input length."""

from typing import Optional

import torch
from torch import nn

from models.encoders.cnn1d import StandardSensorEncoder1D
from models.encoders.tstcc_encoder import TSTCCEncoder


def resolve_tc_timesteps(
    encoder: nn.Module, timesteps: Optional[int] = None,
    in_channels: int = 6, seq_len: int = 128,
) -> int:
    """Standard=3, original TS-TCC=6; others floor(40% of T_out).

    An explicit horizon overrides these defaults. Probe in eval mode without
    changing BN buffers, RNG state or the original per-module training modes.
    """
    modes = {module: module.training for module in encoder.modules()}
    parameter = next(encoder.parameters())
    encoder.eval()
    try:
        with torch.no_grad():
            features = encoder(torch.zeros(
                2, in_channels, seq_len, device=parameter.device, dtype=parameter.dtype,
            ))
    finally:
        for module, training in modes.items():
            module.training = training
    if features.ndim != 3:
        raise ValueError(f"TC requires (B, F, T_out), got {tuple(features.shape)}")
    length = features.shape[-1]
    if timesteps is None:
        if isinstance(encoder, StandardSensorEncoder1D):
            timesteps = 3
        elif isinstance(encoder, TSTCCEncoder):
            timesteps = 6
        else:
            timesteps = max(1, int(0.4 * length))
    if not 1 <= timesteps < length:
        raise ValueError(f"TC horizon must satisfy 1 <= K < T_out; K={timesteps}, T_out={length}")
    return timesteps


def is_zou_recipe(backbone: str, tc_type: str, augmentation: str) -> bool:
    """True for the complete Zou et al. recipe, not individual ablations."""
    return (backbone, tc_type, augmentation) == ("tstcc_lstm", "contrastive_transformer", "fft")
