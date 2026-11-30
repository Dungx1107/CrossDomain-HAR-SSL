"""
===============================================================================
MODULE: PCL MODEL — encoder + projection + MOMENTUM ENCODER + QUEUE (không chứa loss)
===============================================================================
Đặt file tại: models/ssl/pcl/pcl_model.py

VAI TRÒ
    Biến 2 view (query / key) thành 2 embedding L2-chuẩn hóa (B, D):
        q : qua encoder + projection (CÓ gradient)
        k : qua momentum encoder + projection momentum (KHÔNG gradient, EMA của encoder)
    Phân cụm (k-means) ở models/ssl/pcl/clustering.py, loss ở losses/pcl_loss.py,
    lịch học / E-step mỗi epoch ở engines/pretrain_ssl/pcl/pcl_trainer.py.

DÒNG CHẢY SHAPE (B = batch, F = feature_dim, D = projection_dim, Q = queue_size)
    x (B, C, T) -> encoder -> (B, F) hoặc (B, F, T') rồi AdaptiveAvgPool1d -> (B, F)
                -> ProjectionHead (đã L2-normalize) -> (B, D)
    queue (Q, D): các key cũ làm âm bản cho InfoNCE.

[ĐỐI CHIẾU] Bài báo / MoCo: momentum encoder cập nhật EMA m = 0.999, queue FIFO.
[LƯU Ý] Single GPU: không có "shuffle BN" của MoCo. BatchNorm trong momentum encoder dùng thống kê của
        chính batch key, nên về lý thuyết có thể rò rỉ thông tin giữa q và k. Nếu inst_acc (độ chính xác
        InfoNCE) tiến sát 100% rất sớm, hãy nghi ngờ điều này.
[LƯU Ý] Chỉ `self.encoder` được lưu làm checkpoint (đúng thứ fine-tune / few-shot cần).
===============================================================================
"""

import copy
from itertools import chain

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.heads.projection import ProjectionHead


class PCLModel(nn.Module):
    def __init__(
            self,
            encoder: nn.Module,
            feature_dim: int = 128,
            projection_dim: int = 64,
            queue_size: int = 4096,
            momentum: float = 0.999,
    ):
        """
        Args:
            encoder        : backbone, đầu ra (B, F) hoặc (B, F, T').
            feature_dim    : F, phải KHỚP đầu ra thật của encoder.
            projection_dim : D, chiều không gian nhúng.
            queue_size     : Q, số key âm bản lưu trong queue.
            momentum       : m của EMA.
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
        self.queue_size = queue_size
        self.momentum = momentum

        # Gộp theo trục thời gian khi encoder trả (B, F, T') (không có tham số, dùng chung q/k)
        self.pool = nn.AdaptiveAvgPool1d(1)

        # ---- Nhánh query (được học bằng gradient) -------------------------------------
        self.encoder = encoder
        self.projection_head = ProjectionHead(
            feature_dim=feature_dim, projection_dim=projection_dim, hidden_dim=feature_dim
        )

        # ---- Nhánh momentum (EMA, không gradient) -------------------------------------
        self.encoder_k = copy.deepcopy(self.encoder)
        self.projection_head_k = copy.deepcopy(self.projection_head)
        for p in chain(self.encoder_k.parameters(), self.projection_head_k.parameters()):
            p.requires_grad = False

        # ---- Queue FIFO (Q, D) --------------------------------------------------------
        self.register_buffer("queue", F.normalize(torch.randn(queue_size, projection_dim), dim=1))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    # -------------------------------------------------------------------------
    def _backbone(self, encoder: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """x (B, C, T) -> đặc trưng (B, F)."""
        feat = encoder(x)
        if feat.dim() == 2:
            return feat
        if feat.dim() == 3:
            return self.pool(feat).flatten(1)
        raise ValueError(f"Tensor encoder không hợp lệ: {feat.shape}")

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Nhánh query: x (B, C, T) -> (B, D), L2-chuẩn hóa, CÓ gradient."""
        return self.projection_head(self._backbone(self.encoder, x))

    @torch.no_grad()
    def momentum_embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Nhánh momentum: x (B, C, T) -> (B, D), L2-chuẩn hóa, KHÔNG gradient.
        Cũng được dùng cho E-step (trích đặc trưng toàn bộ dữ liệu để k-means) ở chế độ eval.
        """
        return self.projection_head_k(self._backbone(self.encoder_k, x))

    @torch.no_grad()
    def _momentum_update(self) -> None:
        """θ_k <- m * θ_k + (1 - m) * θ_q  (chỉ tham số; buffer BN của nhánh k tự cập nhật khi forward)."""
        m = self.momentum
        for p_q, p_k in zip(
                chain(self.encoder.parameters(), self.projection_head.parameters()),
                chain(self.encoder_k.parameters(), self.projection_head_k.parameters()),
        ):
            p_k.data.mul_(m).add_(p_q.data, alpha=1.0 - m)

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor) -> None:
        """Đẩy B key mới vào queue (ghi đè key cũ nhất, quấn vòng)."""
        b = keys.shape[0]
        assert b <= self.queue_size, f"batch {b} lớn hơn queue_size {self.queue_size}"
        ptr = int(self.queue_ptr)
        idx = (torch.arange(b, device=keys.device) + ptr) % self.queue_size
        self.queue[idx] = keys.detach()
        self.queue_ptr[0] = (ptr + b) % self.queue_size

    # -------------------------------------------------------------------------
    def forward(self, x_q: torch.Tensor, x_k: torch.Tensor):
        """
        Args:
            x_q : view đi qua encoder          (B, C, T)
            x_k : view đi qua momentum encoder (B, C, T)
        Returns:
            q : (B, D) có gradient
            k : (B, D) không gradient

        Thứ tự giống MoCo: cập nhật momentum encoder TRƯỚC khi tính key.
        Sau khi tính loss, trainer gọi model.enqueue(k).
        """
        q = self.embed(x_q)
        with torch.no_grad():
            self._momentum_update()
            k = self.momentum_embed(x_k)
        return q, k