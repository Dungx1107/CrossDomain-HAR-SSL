"""
===============================================================================
MODULE: TS-TCC + MULTI-LAYER LSTM ENCODER (Zou et al., 2022 - cải tiến #2)
===============================================================================
Đặt file tại: models/encoders/tstcc_lstm_encoder.py

Ý tưởng bài báo:
    Giữ 3 khối Conv của TS-TCC (đặc trưng cục bộ), thêm 1 lớp LSTM sau MỖI khối
    (đặc trưng toàn cục / phụ thuộc dài hạn):

        x -> [Conv-BN-ReLU-MaxPool(-Dropout)] -> LSTM
          -> [Conv-BN-ReLU-MaxPool]           -> LSTM
          -> [Conv-BN-ReLU-MaxPool]           -> LSTM -> z

Cách làm: TÁI DÙNG nguyên 3 khối conv của `TSTCCEncoder` (cùng kernel, padding,
dropout); bỏ padding ở MaxPool riêng cho backbone này để khớp Hình 3.

Input : (B, in_channels, 128)
Output: (B, feature_dim, 16)   <- CÙNG dạng với TSTCCEncoder

Luồng shape (mặc định):
    (B, 6, 128)
    block1 -> (B, 32, 64)  -> lstm1 (hidden 32)
    block2 -> (B, 64, 32)  -> lstm2 (hidden 64)
    block3 -> (B, 128, 16) -> lstm3 (hidden 128)

Lưu ý:
    - Encoder có đúng 3 child module (stage1..3), mỗi stage = conv + LSTM, nên khi
      fine-tune `--freeze_modes partial:N` sẽ mở N stage cuối (N <= 3).
    - LSTM MỘT CHIỀU để không rò rỉ thông tin tương lai sang nhánh TC.
    - Hình 3: chiều dài giảm theo n/2, n/4, n/8 (=64, 32, 16).
===============================================================================
"""

import torch
import torch.nn as nn

from models.encoders.tstcc_encoder import TSTCCEncoder


class _ConvLSTMStage(nn.Module):
    """1 stage = khối conv gốc của TS-TCC + 1 LSTM một chiều: (B, C_in, T) -> (B, C, T')."""

    def __init__(self, conv_block: nn.Module, channels: int, lstm_layers: int = 1):
        super().__init__()
        self.conv = conv_block
        self.lstm = nn.LSTM(
            input_size=channels,
            hidden_size=channels,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=False,  # BẮT BUỘC một chiều (không nhìn tương lai)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)                      # (B, C, T')
        y, _ = self.lstm(x.transpose(1, 2))   # (B, T', C)
        return y.transpose(1, 2).contiguous() # (B, C, T')


class TSTCCLSTMEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        feature_dim: int = 128,
        kernel_size: int = 8,
        stride: int = 1,
        dropout: float = 0.35,
        lstm_layers: int = 1,
    ):
        """
        Args:
            in_channels : Số kênh cảm biến đầu vào.
            feature_dim : Số kênh đặc trưng đầu ra (128).
            kernel_size : Kernel của block 1 (như TS-TCC, 8).
            stride      : Stride của Conv (1).
            dropout     : Dropout ở block 1 (0.35).
            lstm_layers : Số lớp LSTM xếp chồng trong mỗi stage (bài báo: 1).
        """
        super().__init__()
        self.feature_dim = feature_dim

        # Tái dùng nguyên 3 khối conv của TS-TCC
        base = TSTCCEncoder(
            in_channels=in_channels,
            feature_dim=feature_dim,
            kernel_size=kernel_size,
            stride=stride,
            dropout=dropout,
        )
        # Even-width padded convolutions add one step. Unpadded stride-2
        # pooling then gives the halving drawn in Figure 3.
        for block in (base.conv_block1, base.conv_block2, base.conv_block3):
            for layer in block:
                if isinstance(layer, nn.MaxPool1d):
                    layer.padding = 0

        # 3 child module có tham số: stage1..3  ->  freeze 'partial:N' mở N stage cuối
        # (mỗi stage = conv + LSTM), khớp cách model_builder chia "khối" theo named_children().
        self.stage1 = _ConvLSTMStage(base.conv_block1, 32, lstm_layers)
        self.stage2 = _ConvLSTMStage(base.conv_block2, 64, lstm_layers)
        self.stage3 = _ConvLSTMStage(base.conv_block3, feature_dim, lstm_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)  # (B, 32, 64)
        x = self.stage2(x)  # (B, 64, 32)
        x = self.stage3(x)  # (B, 128, 16)
        return x