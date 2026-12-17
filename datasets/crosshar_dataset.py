"""
===============================================================================
MODULE: CROSSHAR PHYSICALLY-INFORMED AUGMENTATION & DATASET WRAPPER
===============================================================================
Các thành phần dữ liệu cho CrossHAR-style:
1. Physical3DAugmentation: Ma trận hoán vị 3D (6 góc xoay trực giao) áp dụng
   đồng bộ cho cả 3 trục Acc và 3 trục Gyro.
2. ChannelInstanceNorm: Chuẩn hóa Instance Normalization trên từng kênh riêng biệt.
3. Sinh 2 view cho Contrastive Regularization:
   - View x^-: Biến đổi biên độ với nhiễu Gauss N(2, 1.1)
   - View x^+: Cắt đoạn (permutation) và thêm nhiễu ngẫu nhiên
4. CrossHARPretrainDataset: Đóng gói trả về bộ 3 tensor cho từng mẫu:
   (x_raw_normalized, x_neg, x_pos) phục vụ cả 2 nhánh MSM và Contrastive.
===============================================================================
"""

import sys
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class Physical3DAugmentation:
    """
    Tăng cường dữ liệu vật lý dựa trên 6 ma trận hoán vị trực giao (3D Permutations).
    Áp dụng đồng bộ cho cụm Gia tốc kế (kênh 0,1,2) và Con quay hồi chuyển (kênh 3,4,5).
    """
    def __init__(self):
        # 6 hoán vị trục tương ứng với 6 hướng trực giao không gian 3D
        self.permutations = [
            [0, 1, 2],  # (x, y, z) - gốc
            [0, 2, 1],  # (x, z, y)
            [1, 0, 2],  # (y, x, z)
            [1, 2, 0],  # (y, z, x)
            [2, 0, 1],  # (z, x, y)
            [2, 1, 0],  # (z, y, x)
        ]

    def apply_permutation(self, x: torch.Tensor, perm_idx: int) -> torch.Tensor:
        """
        Hoán đổi trục trên tensor tín hiệu x có shape (6, L).
        """
        perm = self.permutations[perm_idx]
        x_aug = x.clone()

        # Hoán vị 3 trục gia tốc kế (kênh 0, 1, 2)
        x_aug[0:3, :] = x[perm, :]

        # Hoán vị 3 trục con quay hồi chuyển (kênh 3, 4, 5) theo cùng một thứ tự
        gyro_perm = [p + 3 for p in perm]
        x_aug[3:6, :] = x[gyro_perm, :]

        return x_aug

    def expand_dataset_6x(self, X: torch.Tensor) -> torch.Tensor:
        """
        Nhân 6 lần dung lượng dữ liệu bằng cách áp dụng toàn bộ 6 hoán vị cho mỗi mẫu.
        Input: X shape (N, 6, L)
        Output: X_expanded shape (6 * N, 6, L)
        """
        augmented_list = []
        for p_idx in range(6):
            perm = self.permutations[p_idx]
            x_perm = X.clone()
            x_perm[:, 0:3, :] = X[:, perm, :]
            gyro_perm = [p + 3 for p in perm]
            x_perm[:, 3:6, :] = X[:, gyro_perm, :]
            augmented_list.append(x_perm)

        return torch.cat(augmented_list, dim=0)


def channel_instance_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Per-channel population variance, matching nn.InstanceNorm1d.

    No learnable parameters or running statistics; supports (C,T) / (B,C,T).
    """
    if x.dim() not in (2, 3):
        raise ValueError(f"Expected (C,T) or (B,C,T), got {tuple(x.shape)}")
    variance, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    return (x - mean) * torch.rsqrt(variance + eps)


class ContrastiveViewGenerator:
    """
    Sinh cặp view tích cực (Positive Pair) cho Nhánh 2 (Contrastive Regularization):
    - View 1 (x^-): Scale biên độ với phân phối Gauss N(2, 1.1)
    - View 2 (x^+): Cắt chia chuỗi thành các phân đoạn, xáo trộn (permutation) + Gaussian jitter
    """
    def __init__(self, num_segments: int = 8, jitter_sigma: float = 0.01):
        if num_segments < 2 or jitter_sigma < 0:
            raise ValueError("num_segments >= 2 and jitter_sigma >= 0 required")
        self.num_segments = num_segments
        self.jitter_sigma = jitter_sigma

    def generate_views(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Input: x shape (C=6, L=128)
        Output: (x_neg, x_pos) đều có shape (C, L)
        """
        length = x.size(-1)

        # Mỗi timestep có một hệ số riêng, dùng chung cho cả Acc và Gyro.
        scale = torch.randn(length, device=x.device, dtype=x.dtype) * 1.1 + 2.0
        x_neg = x * scale

        # Official max_segments=8 draws 1..7 random-length segments. Split at
        # internal boundaries so no empty segments and no dropped tail samples.
        segment_count = int(torch.randint(1, min(self.num_segments, length + 1), ()).item())
        if segment_count > 1:
            cuts = (torch.randperm(length - 1)[:segment_count - 1] + 1).sort().values.tolist()
            boundaries = [0, *cuts, length]
            segments = [x[:, left:right] for left, right in zip(boundaries, boundaries[1:])]
            order = torch.randperm(segment_count).tolist()
            x_shuffled = torch.cat([segments[i] for i in order], dim=-1)
        else:
            x_shuffled = x
        x_pos = x_shuffled + torch.randn_like(x_shuffled) * self.jitter_sigma

        # Chuẩn hóa lại cả 2 view qua Instance Norm để giữ thang đo ổn định
        x_neg = channel_instance_norm(x_neg)
        x_pos = channel_instance_norm(x_pos)

        return x_neg, x_pos


class CrossHARPretrainDataset(Dataset):
    """
    PyTorch Dataset cho bước Pretrain phân cấp của CrossHAR.
    Tự động chuẩn hóa Instance Norm và sinh view tương phản theo từng mẫu.
    """
    def __init__(self, X: torch.Tensor):
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)
        else:
            X = X.float()

        if X.ndim == 3 and X.shape[1] == 128 and X.shape[2] == 6:
            X = X.permute(0, 2, 1)

        self.samples = X
        self.view_gen = ContrastiveViewGenerator()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            x_raw: Tín hiệu gốc đã chuẩn hóa qua Instance Norm (đưa vào Nhánh 1: MSM)
            x_neg: View 1 (đưa vào Nhánh 2: Contrastive)
            x_pos: View 2 (đưa vào Nhánh 2: Contrastive)
        """
        raw = self.samples[idx]
        x_raw = channel_instance_norm(raw)
        # Augment raw values first, then normalize each view (official order).
        x_neg, x_pos = self.view_gen.generate_views(raw)
        return x_raw, x_neg, x_pos